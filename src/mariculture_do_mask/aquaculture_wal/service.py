"""SQLite WAL ledger implementation with BEGIN IMMEDIATE optimistic locking."""

from __future__ import annotations

import json
import sqlite3
import time
from typing import Any, Mapping
import uuid

from .contracts import (
    CalibrationRuleSet,
    CalibrationVersionError,
    CheckpointSnapshot,
    LedgerStateSnapshot,
    OptimisticLockConflictError,
    ShardCommitOutcome,
    ShardCommitRecord,
    ShardLedgerError,
    compute_rule_digest,
)


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS calibration_rules (
    version INTEGER PRIMARY KEY,
    rule_digest TEXT NOT NULL,
    params_json TEXT NOT NULL,
    active INTEGER NOT NULL,
    created_utc INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS ledger_meta (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    lock_rev INTEGER NOT NULL,
    fence_epoch INTEGER NOT NULL,
    active_version INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS shard_commits (
    commit_id TEXT PRIMARY KEY,
    idempotency_key TEXT UNIQUE NOT NULL,
    cage_id TEXT NOT NULL,
    shard_id TEXT NOT NULL,
    window_epoch INTEGER NOT NULL,
    rule_version INTEGER NOT NULL,
    status TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    fold_digest TEXT NOT NULL,
    created_utc INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_shard_commits_status ON shard_commits(status, window_epoch);

CREATE TABLE IF NOT EXISTS model_checkpoints (
    checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT,
    rule_version INTEGER NOT NULL,
    rule_digest TEXT NOT NULL,
    fence_epoch INTEGER NOT NULL,
    lock_rev INTEGER NOT NULL,
    respiration_rate REAL NOT NULL,
    salinity_coef REAL NOT NULL,
    current_coef REAL NOT NULL,
    momentum_json TEXT NOT NULL,
    active INTEGER NOT NULL,
    created_utc INTEGER NOT NULL
);
"""


class AquacultureWalStore:
    """Thread-safe SQLite WAL ledger for cage shard commits, checkpoints, and rollbacks."""

    def __init__(
        self,
        db_path: str = ":memory:",
        initial_params: Mapping[str, float] | None = None,
    ) -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._journal_mode = self._configure_pragmas()
        self._init_schema(initial_params)

    def _configure_pragmas(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode=WAL").fetchone()
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=3000")
        return str(row[0]).lower() if row else "memory"

    def _init_schema(self, initial_params: Mapping[str, float] | None) -> None:
        self._conn.executescript(_SCHEMA_SQL)
        meta = self._conn.execute("SELECT lock_rev, fence_epoch, active_version FROM ledger_meta WHERE id = 1").fetchone()
        if meta is not None:
            return
        base_rule = CalibrationRuleSet(version=1, rule_digest="")
        params = base_rule.to_param_dict()
        if initial_params:
            for key in params:
                if key in initial_params:
                    params[key] = float(initial_params[key])
        digest = compute_rule_digest(params)
        now_utc = int(time.time())
        self._begin_immediate()
        try:
            self._conn.execute(
                "INSERT INTO calibration_rules(version, rule_digest, params_json, active, created_utc) VALUES (?, ?, ?, 1, ?)",
                (1, digest, json.dumps(params, sort_keys=True), now_utc),
            )
            self._conn.execute(
                "INSERT INTO ledger_meta(id, lock_rev, fence_epoch, active_version) VALUES (1, 1, 1, 1)"
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def _begin_immediate(self) -> None:
        self._conn.execute("BEGIN IMMEDIATE")

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def _row_to_rule(self, row: sqlite3.Row, fence_epoch: int) -> CalibrationRuleSet:
        params = json.loads(row["params_json"])
        return CalibrationRuleSet(
            version=int(row["version"]),
            rule_digest=str(row["rule_digest"]),
            do_floor_mg_l=float(params["do_floor_mg_l"]),
            do_ceiling_mg_l=float(params["do_ceiling_mg_l"]),
            salinity_ref_psu=float(params["salinity_ref_psu"]),
            current_ref_mps=float(params["current_ref_mps"]),
            variance_eps=float(params["variance_eps"]),
            learning_rate=float(params["learning_rate"]),
            tidal_decay=float(params["tidal_decay"]),
            max_grad_norm=float(params["max_grad_norm"]),
            bloom_gate_threshold=float(params["bloom_gate_threshold"]),
            bloom_attenuation=float(params["bloom_attenuation"]),
            fence_epoch=fence_epoch,
        )

    @staticmethod
    def _row_to_shard(row: sqlite3.Row) -> ShardCommitRecord:
        return ShardCommitRecord(
            commit_id=str(row["commit_id"]),
            idempotency_key=str(row["idempotency_key"]),
            cage_id=str(row["cage_id"]),
            shard_id=str(row["shard_id"]),
            window_epoch=int(row["window_epoch"]),
            rule_version=int(row["rule_version"]),
            status=str(row["status"]),
            payload_json=str(row["payload_json"]),
            fold_digest=str(row["fold_digest"]),
            created_utc=int(row["created_utc"]),
        )

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> CheckpointSnapshot:
        return CheckpointSnapshot(
            checkpoint_id=int(row["checkpoint_id"]),
            rule_version=int(row["rule_version"]),
            rule_digest=str(row["rule_digest"]),
            fence_epoch=int(row["fence_epoch"]),
            lock_rev=int(row["lock_rev"]),
            respiration_rate=float(row["respiration_rate"]),
            salinity_coef=float(row["salinity_coef"]),
            current_coef=float(row["current_coef"]),
            momentum_json=str(row["momentum_json"]),
            active=bool(row["active"]),
            created_utc=int(row["created_utc"]),
        )

    def get_active_rule(self) -> CalibrationRuleSet:
        """Return the currently active calibration rule set and fence epoch."""
        meta = self._conn.execute("SELECT fence_epoch, active_version FROM ledger_meta WHERE id = 1").fetchone()
        if meta is None:
            raise ShardLedgerError("ledger_meta row missing")
        row = self._conn.execute(
            "SELECT * FROM calibration_rules WHERE version = ?",
            (int(meta["active_version"]),),
        ).fetchone()
        if row is None:
            raise CalibrationVersionError("active calibration rule row missing")
        return self._row_to_rule(row, int(meta["fence_epoch"]))

    def register_rule_version(
        self,
        param_overrides: Mapping[str, float],
        expected_lock_rev: int,
    ) -> tuple[CalibrationRuleSet, int]:
        """Publish a new calibration rule version under optimistic lock protection."""
        self._begin_immediate()
        try:
            meta = self._conn.execute(
                "SELECT lock_rev, fence_epoch, active_version FROM ledger_meta WHERE id = 1"
            ).fetchone()
            current_rev = int(meta["lock_rev"])
            if current_rev != expected_lock_rev:
                raise OptimisticLockConflictError(
                    f"lock_rev mismatch: expected {expected_lock_rev}, actual {current_rev}"
                )
            cur_rule = self._row_to_rule(
                self._conn.execute(
                    "SELECT * FROM calibration_rules WHERE version = ?",
                    (int(meta["active_version"]),),
                ).fetchone(),
                int(meta["fence_epoch"]),
            )
            params = cur_rule.to_param_dict()
            for key, val in param_overrides.items():
                if key in params:
                    params[key] = float(val)
            max_ver = int(self._conn.execute("SELECT COALESCE(MAX(version), 0) FROM calibration_rules").fetchone()[0])
            new_ver = max_ver + 1
            new_rev = current_rev + 1
            new_epoch = int(meta["fence_epoch"]) + 1
            digest = compute_rule_digest(params)
            self._conn.execute("UPDATE calibration_rules SET active = 0")
            self._conn.execute(
                "INSERT INTO calibration_rules(version, rule_digest, params_json, active, created_utc) VALUES (?, ?, ?, 1, ?)",
                (new_ver, digest, json.dumps(params, sort_keys=True), int(time.time())),
            )
            self._conn.execute("UPDATE model_checkpoints SET active = 0 WHERE active = 1")
            self._conn.execute(
                "UPDATE ledger_meta SET lock_rev = ?, fence_epoch = ?, active_version = ? WHERE id = 1",
                (new_rev, new_epoch, new_ver),
            )
            self._conn.execute("COMMIT")
            row = self._conn.execute("SELECT * FROM calibration_rules WHERE version = ?", (new_ver,)).fetchone()
            return self._row_to_rule(row, new_epoch), new_rev
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def rollback_to_version(
        self,
        target_version: int,
        expected_lock_rev: int,
    ) -> tuple[CalibrationRuleSet, int]:
        """Roll back to an earlier calibration rule version and isolate stale checkpoints."""
        self._begin_immediate()
        try:
            meta = self._conn.execute(
                "SELECT lock_rev, fence_epoch FROM ledger_meta WHERE id = 1"
            ).fetchone()
            current_rev = int(meta["lock_rev"])
            if current_rev != expected_lock_rev:
                raise OptimisticLockConflictError(
                    f"lock_rev mismatch on rollback: expected {expected_lock_rev}, actual {current_rev}"
                )
            target_row = self._conn.execute(
                "SELECT * FROM calibration_rules WHERE version = ?",
                (target_version,),
            ).fetchone()
            if target_row is None:
                raise CalibrationVersionError(f"target calibration version {target_version} does not exist")

            new_rev = current_rev + 1
            new_epoch = int(meta["fence_epoch"]) + 1
            self._conn.execute("UPDATE calibration_rules SET active = 0")
            self._conn.execute("UPDATE calibration_rules SET active = 1 WHERE version = ?", (target_version,))
            self._conn.execute("UPDATE model_checkpoints SET active = 0 WHERE active = 1")
            self._conn.execute(
                "UPDATE ledger_meta SET lock_rev = ?, fence_epoch = ?, active_version = ? WHERE id = 1",
                (new_rev, new_epoch, target_version),
            )
            self._conn.execute("COMMIT")
            return self._row_to_rule(target_row, new_epoch), new_rev
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def commit_shard(
        self,
        idempotency_key: str,
        cage_id: str,
        shard_id: str,
        window_epoch: int,
        rule_version: int,
        payload: Any,
        fold_digest: str,
        expected_lock_rev: int,
    ) -> ShardCommitOutcome:
        """Idempotently commit a cage shard fold under BEGIN IMMEDIATE optimistic lock."""
        if not idempotency_key.strip():
            raise ShardLedgerError("idempotency_key cannot be empty")
        self._begin_immediate()
        try:
            existing = self._conn.execute(
                "SELECT * FROM shard_commits WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            meta = self._conn.execute("SELECT lock_rev, active_version FROM ledger_meta WHERE id = 1").fetchone()
            current_rev = int(meta["lock_rev"])
            if existing is not None:
                self._conn.execute("COMMIT")
                return ShardCommitOutcome(
                    record=self._row_to_shard(existing),
                    deduplicated=True,
                    lock_rev=current_rev,
                )
            active_version = int(meta["active_version"])
            if rule_version != active_version:
                raise CalibrationVersionError(
                    f"stale shard rule_version {rule_version}; active version is {active_version}"
                )
            if current_rev != expected_lock_rev:
                raise OptimisticLockConflictError(
                    f"lock_rev mismatch on shard commit: expected {expected_lock_rev}, actual {current_rev}"
                )
            commit_id = f"cmt-{uuid.uuid4().hex[:12]}"
            payload_json = json.dumps(payload, sort_keys=True)
            now_utc = int(time.time())
            self._conn.execute(
                """
                INSERT INTO shard_commits(
                    commit_id, idempotency_key, cage_id, shard_id, window_epoch,
                    rule_version, status, payload_json, fold_digest, created_utc
                ) VALUES (?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?, ?)
                """,
                (
                    commit_id,
                    idempotency_key,
                    cage_id,
                    shard_id,
                    int(window_epoch),
                    int(rule_version),
                    payload_json,
                    fold_digest,
                    now_utc,
                ),
            )
            new_rev = current_rev + 1
            self._conn.execute("UPDATE ledger_meta SET lock_rev = ? WHERE id = 1", (new_rev,))
            self._conn.execute("COMMIT")
            row = self._conn.execute("SELECT * FROM shard_commits WHERE commit_id = ?", (commit_id,)).fetchone()
            return ShardCommitOutcome(
                record=self._row_to_shard(row),
                deduplicated=False,
                lock_rev=new_rev,
            )
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def retract_shard(
        self,
        shard_id: str,
        expected_lock_rev: int,
    ) -> tuple[int, int]:
        """Retract a late or fouled shard and advance lock_rev atomically."""
        self._begin_immediate()
        try:
            meta = self._conn.execute("SELECT lock_rev FROM ledger_meta WHERE id = 1").fetchone()
            current_rev = int(meta["lock_rev"])
            if current_rev != expected_lock_rev:
                raise OptimisticLockConflictError(
                    f"lock_rev mismatch on retraction: expected {expected_lock_rev}, actual {current_rev}"
                )
            cur = self._conn.execute(
                "UPDATE shard_commits SET status = 'RETRACTED' WHERE shard_id = ? AND status = 'ACTIVE'",
                (shard_id,),
            )
            retracted_count = int(cur.rowcount)
            new_rev = current_rev + 1
            self._conn.execute("UPDATE ledger_meta SET lock_rev = ? WHERE id = 1", (new_rev,))
            self._conn.execute("COMMIT")
            return retracted_count, new_rev
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def save_checkpoint(
        self,
        rule_version: int,
        rule_digest: str,
        fence_epoch: int,
        respiration_rate: float,
        salinity_coef: float,
        current_coef: float,
        momentum: Mapping[str, float],
        expected_lock_rev: int,
    ) -> CheckpointSnapshot:
        """Persist an active respiration-rate checkpoint bound to the active version."""
        self._begin_immediate()
        try:
            meta = self._conn.execute(
                "SELECT lock_rev, fence_epoch, active_version FROM ledger_meta WHERE id = 1"
            ).fetchone()
            current_rev = int(meta["lock_rev"])
            if current_rev != expected_lock_rev:
                raise OptimisticLockConflictError(
                    f"lock_rev mismatch on checkpoint save: expected {expected_lock_rev}, actual {current_rev}"
                )
            if rule_version != int(meta["active_version"]) or fence_epoch != int(meta["fence_epoch"]):
                raise CalibrationVersionError("cannot save checkpoint for inactive rule version or epoch")
            new_rev = current_rev + 1
            self._conn.execute("UPDATE model_checkpoints SET active = 0 WHERE active = 1")
            cur = self._conn.execute(
                """
                INSERT INTO model_checkpoints(
                    rule_version, rule_digest, fence_epoch, lock_rev,
                    respiration_rate, salinity_coef, current_coef,
                    momentum_json, active, created_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    rule_version,
                    rule_digest,
                    fence_epoch,
                    new_rev,
                    float(respiration_rate),
                    float(salinity_coef),
                    float(current_coef),
                    json.dumps(dict(momentum), sort_keys=True),
                    int(time.time()),
                ),
            )
            self._conn.execute("UPDATE ledger_meta SET lock_rev = ? WHERE id = 1", (new_rev,))
            self._conn.execute("COMMIT")
            row = self._conn.execute(
                "SELECT * FROM model_checkpoints WHERE checkpoint_id = ?",
                (int(cur.lastrowid),),
            ).fetchone()
            return self._row_to_checkpoint(row)
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def get_ledger_state(self) -> LedgerStateSnapshot:
        """Read current lock_rev, fence_epoch, active rule, shards, and active checkpoint."""
        meta = self._conn.execute(
            "SELECT lock_rev, fence_epoch, active_version FROM ledger_meta WHERE id = 1"
        ).fetchone()
        rule = self.get_active_rule()
        shard_rows = self._conn.execute(
            "SELECT * FROM shard_commits ORDER BY created_utc ASC, commit_id ASC"
        ).fetchall()
        active_shards = tuple(self._row_to_shard(r) for r in shard_rows if r["status"] == "ACTIVE")
        retracted_shards = tuple(self._row_to_shard(r) for r in shard_rows if r["status"] == "RETRACTED")
        ckpt_row = self._conn.execute(
            "SELECT * FROM model_checkpoints WHERE active = 1 ORDER BY checkpoint_id DESC LIMIT 1"
        ).fetchone()
        return LedgerStateSnapshot(
            lock_rev=int(meta["lock_rev"]),
            fence_epoch=int(meta["fence_epoch"]),
            active_rule=rule,
            active_shards=active_shards,
            retracted_shards=retracted_shards,
            latest_checkpoint=self._row_to_checkpoint(ckpt_row) if ckpt_row else None,
            journal_mode=self._journal_mode,
        )
