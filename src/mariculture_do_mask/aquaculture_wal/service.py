"""SQLite WAL ledger implementation with BEGIN IMMEDIATE optimistic locking.

Beyond the original shard commit / checkpoint / rollback surface this module
owns the *effective-shard caliber* state machine:

* ``shard_commits`` stays an append-only version history (every ingest,
  backfill and retraction is retained, never deleted).
* ``shard_heads`` records the single effective commit per ``(cage_id,
  shard_id)`` key, so a same-shard backfill contributes exactly once and a
  retraction removes only the current effective version.
* ``cage_caliber`` / ``region_caliber`` carry monotonic per-cage and
  region-wide effective revisions used by the reconciliation boundary.
* ``reconcile_runs`` is the versioned reconciliation audit ledger.
"""

from __future__ import annotations

import functools
import json
import sqlite3
import threading
import time
from typing import Any, Mapping
import uuid

from .contracts import (
    CalibrationRuleSet,
    CalibrationVersionError,
    CaliberSnapshot,
    CheckpointSnapshot,
    LedgerStateSnapshot,
    OptimisticLockConflictError,
    ReconcileRunRecord,
    ShardCommitOutcome,
    ShardCommitRecord,
    ShardEventResult,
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
    created_utc INTEGER NOT NULL,
    shard_revision INTEGER NOT NULL DEFAULT 1,
    shard_key TEXT NOT NULL DEFAULT '',
    effective INTEGER NOT NULL DEFAULT 1,
    source TEXT NOT NULL DEFAULT 'INGEST',
    supersedes_commit_id TEXT
);

CREATE INDEX IF NOT EXISTS idx_shard_commits_status ON shard_commits(status, window_epoch);
CREATE INDEX IF NOT EXISTS idx_shard_commits_key ON shard_commits(shard_key, shard_revision);

CREATE TABLE IF NOT EXISTS shard_heads (
    shard_key TEXT PRIMARY KEY,
    cage_id TEXT NOT NULL,
    shard_id TEXT NOT NULL,
    head_commit_id TEXT NOT NULL,
    revision INTEGER NOT NULL,
    status TEXT NOT NULL,
    operation TEXT NOT NULL,
    lock_rev INTEGER NOT NULL,
    updated_utc INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_shard_heads_status ON shard_heads(status);

CREATE TABLE IF NOT EXISTS cage_caliber (
    cage_id TEXT PRIMARY KEY,
    cage_revision INTEGER NOT NULL,
    rule_version INTEGER NOT NULL,
    rule_digest TEXT NOT NULL,
    fence_epoch INTEGER NOT NULL,
    effective_digest TEXT NOT NULL DEFAULT '',
    updated_utc INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS region_caliber (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    region_revision INTEGER NOT NULL,
    rule_version INTEGER NOT NULL,
    rule_digest TEXT NOT NULL,
    fence_epoch INTEGER NOT NULL,
    caliber_digest TEXT NOT NULL DEFAULT '',
    updated_utc INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS reconcile_runs (
    reconcile_seq INTEGER PRIMARY KEY AUTOINCREMENT,
    operation TEXT NOT NULL,
    scope TEXT NOT NULL,
    affected_cages_json TEXT NOT NULL,
    shard_key TEXT NOT NULL DEFAULT '',
    shard_id TEXT NOT NULL DEFAULT '',
    idempotency_key TEXT NOT NULL DEFAULT '',
    region_revision INTEGER NOT NULL,
    cage_revisions_json TEXT NOT NULL,
    rule_version INTEGER NOT NULL,
    fence_epoch INTEGER NOT NULL,
    applied INTEGER NOT NULL,
    detail_json TEXT NOT NULL DEFAULT '{}',
    created_utc INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_reconcile_runs_seq ON reconcile_runs(reconcile_seq);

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

#: Status values retained in the append-only shard history.
STATUS_ACTIVE = "ACTIVE"
STATUS_RETRACTED = "RETRACTED"
STATUS_SUPERSEDED = "SUPERSEDED"

SCOPE_CAGE = "CAGE"
SCOPE_REGION = "REGION"


def make_shard_key(cage_id: str, shard_id: str) -> str:
    """Canonical identity key for one cage shard version chain."""
    return f"{str(cage_id).strip()}\x00{str(shard_id).strip()}"


def cages_from_payload(payload: Any) -> tuple[str, ...]:
    """Extract distinct cage ids carried by a persisted fold payload."""
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except (ValueError, TypeError):
            return ()
    if not isinstance(payload, Mapping):
        return ()
    accumulators = payload.get("accumulators")
    if not isinstance(accumulators, (list, tuple)):
        return ()
    seen: list[str] = []
    for item in accumulators:
        if isinstance(item, Mapping):
            cage = str(item.get("cage_id", "")).strip()
            if cage and cage not in seen:
                seen.append(cage)
    return tuple(seen)


def _connection_locked(read_fn):
    """Serialize a read on the shared connection against write transactions.

    The lock is reentrant, so read helpers invoked from inside an already-locked
    event transaction (e.g. caliber snapshot during idempotent replay) do not
    deadlock.
    """

    @functools.wraps(read_fn)
    def wrapper(self: "AquacultureWalStore", *args: Any, **kwargs: Any) -> Any:
        with self._tx_lock:
            return read_fn(self, *args, **kwargs)

    return wrapper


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
        # Serializes multi-statement write transactions on the shared connection so
        # concurrent retract/backfill callers can never interleave BEGIN/COMMIT.
        self._tx_lock = threading.RLock()
        self._journal_mode = self._configure_pragmas()
        self._init_schema(initial_params)

    def _configure_pragmas(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode=WAL").fetchone()
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=3000")
        return str(row[0]).lower() if row else "memory"

    def _init_schema(self, initial_params: Mapping[str, float] | None) -> None:
        self._conn.executescript(_SCHEMA_SQL)
        # Column/identity migration is safe before the bootstrap transaction.
        self._migrate_shard_columns()
        meta = self._conn.execute("SELECT lock_rev, fence_epoch, active_version FROM ledger_meta WHERE id = 1").fetchone()
        if meta is not None:
            # Existing database: backfill effective heads and the region caliber token.
            self._backfill_effective_heads()
            self._seed_region_caliber()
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
            self._conn.execute(
                "INSERT INTO region_caliber(id, region_revision, rule_version, rule_digest, fence_epoch, caliber_digest, updated_utc) "
                "VALUES (1, 1, 1, ?, 1, '', ?)",
                (digest, now_utc),
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._rollback_safe()
            raise
        self._backfill_effective_heads()

    def _migrate_shard_columns(self) -> None:
        """Add effective-shard columns to ``shard_commits`` created by older snapshots."""
        columns = {
            str(row["name"])
            for row in self._conn.execute("PRAGMA table_info(shard_commits)").fetchall()
        }
        additions = (
            ("shard_revision", "INTEGER NOT NULL DEFAULT 1"),
            ("shard_key", "TEXT NOT NULL DEFAULT ''"),
            ("effective", "INTEGER NOT NULL DEFAULT 1"),
            ("source", "TEXT NOT NULL DEFAULT 'INGEST'"),
            ("supersedes_commit_id", "TEXT"),
        )
        for name, declaration in additions:
            if name not in columns:
                self._conn.execute(f"ALTER TABLE shard_commits ADD COLUMN {name} {declaration}")

        legacy_key_rows = self._conn.execute(
            "SELECT commit_id, cage_id, shard_id FROM shard_commits "
            "WHERE shard_key IS NULL OR shard_key = ''"
        ).fetchall()
        for row in legacy_key_rows:
            key = make_shard_key(row["cage_id"], row["shard_id"])
            self._conn.execute(
                "UPDATE shard_commits SET shard_key = ? WHERE commit_id = ?",
                (key, row["commit_id"]),
            )

    def _backfill_effective_heads(self) -> None:
        """Create shard heads for version chains written before the head table existed."""
        head_keys = {
            str(row["shard_key"])
            for row in self._conn.execute("SELECT shard_key FROM shard_heads").fetchall()
        }
        legacy_rows = self._conn.execute(
            "SELECT * FROM shard_commits ORDER BY created_utc ASC, commit_id ASC"
        ).fetchall()
        grouped: dict[str, list[sqlite3.Row]] = {}
        for row in legacy_rows:
            key = str(row["shard_key"]) or make_shard_key(row["cage_id"], row["shard_id"])
            grouped.setdefault(key, []).append(row)
        now_utc = int(time.time())
        for key, rows in grouped.items():
            if key in head_keys:
                continue
            active = [r for r in rows if str(r["status"]) == STATUS_ACTIVE]
            chosen = active[-1] if active else rows[-1]
            revision = max(int(r["shard_revision"] or 1) for r in rows)
            revision = max(revision, len(rows))
            self._conn.execute(
                """
                INSERT OR IGNORE INTO shard_heads(
                    shard_key, cage_id, shard_id, head_commit_id, revision,
                    status, operation, lock_rev, updated_utc
                ) VALUES (?, ?, ?, ?, ?, ?, 'MIGRATE', 0, ?)
                """,
                (
                    key,
                    chosen["cage_id"],
                    chosen["shard_id"],
                    chosen["commit_id"],
                    revision,
                    str(chosen["status"]),
                    now_utc,
                ),
            )

    def _seed_region_caliber(self) -> None:
        """Ensure the singleton region caliber row exists for an upgraded database."""
        region_row = self._conn.execute(
            "SELECT id FROM region_caliber WHERE id = 1"
        ).fetchone()
        if region_row is not None:
            return
        meta = self._conn.execute(
            "SELECT fence_epoch, active_version FROM ledger_meta WHERE id = 1"
        ).fetchone()
        rule = self._conn.execute(
            "SELECT rule_digest FROM calibration_rules WHERE version = ?",
            (int(meta["active_version"]) if meta else 1,),
        ).fetchone()
        self._conn.execute(
            "INSERT INTO region_caliber(id, region_revision, rule_version, rule_digest, fence_epoch, caliber_digest, updated_utc) "
            "VALUES (1, 1, ?, ?, ?, '', ?)",
            (
                int(meta["active_version"]) if meta else 1,
                str(rule["rule_digest"]) if rule else "",
                int(meta["fence_epoch"]) if meta else 1,
                int(time.time()),
            ),
        )

    def _begin_immediate(self) -> None:
        self._conn.execute("BEGIN IMMEDIATE")

    def _rollback_safe(self) -> None:
        """Roll back the current transaction, ignoring the no-transaction case."""
        try:
            self._conn.execute("ROLLBACK")  # noqa: S608 - fixed SQL statement
        except sqlite3.Error:
            pass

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
        keys = row.keys()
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
            shard_revision=int(row["shard_revision"]) if "shard_revision" in keys else 1,
            shard_key=str(row["shard_key"]) if "shard_key" in keys else "",
            effective=bool(row["effective"]) if "effective" in keys else True,
            source=str(row["source"]) if "source" in keys else "INGEST",
            supersedes_commit_id=(
                str(row["supersedes_commit_id"])
                if "supersedes_commit_id" in keys and row["supersedes_commit_id"] is not None
                else None
            ),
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

    @_connection_locked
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
        with self._tx_lock:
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
                now_utc = int(time.time())
                self._conn.execute("UPDATE calibration_rules SET active = 0")
                self._conn.execute(
                    "INSERT INTO calibration_rules(version, rule_digest, params_json, active, created_utc) VALUES (?, ?, ?, 1, ?)",
                    (new_ver, digest, json.dumps(params, sort_keys=True), now_utc),
                )
                self._conn.execute("UPDATE model_checkpoints SET active = 0 WHERE active = 1")
                self._conn.execute(
                    "UPDATE ledger_meta SET lock_rev = ?, fence_epoch = ?, active_version = ? WHERE id = 1",
                    (new_rev, new_epoch, new_ver),
                )
                region_rev = self._bump_region_caliber_locked(new_ver, digest, new_epoch, now_utc)
                self._insert_reconcile_run_locked(
                    operation="RULE_VERSION",
                    scope=SCOPE_REGION,
                    affected_cages=(),
                    shard_key="",
                    shard_id="",
                    idempotency_key="",
                    region_revision=region_rev,
                    cage_revisions=(),
                    rule_version=new_ver,
                    fence_epoch=new_epoch,
                    applied=True,
                    detail={"param_overrides": {k: float(v) for k, v in param_overrides.items() if k in params}},
                    now_utc=now_utc,
                )
                self._conn.execute("COMMIT")
                row = self._conn.execute("SELECT * FROM calibration_rules WHERE version = ?", (new_ver,)).fetchone()
                return self._row_to_rule(row, new_epoch), new_rev
            except Exception:
                self._rollback_safe()
                raise

    def rollback_to_version(
        self,
        target_version: int,
        expected_lock_rev: int,
    ) -> tuple[CalibrationRuleSet, int]:
        """Roll back to an earlier calibration rule version and isolate stale checkpoints."""
        with self._tx_lock:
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
                now_utc = int(time.time())
                self._conn.execute("UPDATE calibration_rules SET active = 0")
                self._conn.execute("UPDATE calibration_rules SET active = 1 WHERE version = ?", (target_version,))
                self._conn.execute("UPDATE model_checkpoints SET active = 0 WHERE active = 1")
                self._conn.execute(
                    "UPDATE ledger_meta SET lock_rev = ?, fence_epoch = ?, active_version = ? WHERE id = 1",
                    (new_rev, new_epoch, target_version),
                )
                region_rev = self._bump_region_caliber_locked(
                    target_version, str(target_row["rule_digest"]), new_epoch, now_utc
                )
                self._insert_reconcile_run_locked(
                    operation="RULE_ROLLBACK",
                    scope=SCOPE_REGION,
                    affected_cages=(),
                    shard_key="",
                    shard_id="",
                    idempotency_key="",
                    region_revision=region_rev,
                    cage_revisions=(),
                    rule_version=target_version,
                    fence_epoch=new_epoch,
                    applied=True,
                    detail={"target_version": target_version},
                    now_utc=now_utc,
                )
                self._conn.execute("COMMIT")
                return self._row_to_rule(target_row, new_epoch), new_rev
            except Exception:
                self._rollback_safe()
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
        with self._tx_lock:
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
                shard_key = make_shard_key(cage_id, shard_id)
                self._conn.execute(
                    """
                    INSERT INTO shard_commits(
                        commit_id, idempotency_key, cage_id, shard_id, window_epoch,
                        rule_version, status, payload_json, fold_digest, created_utc,
                        shard_key, shard_revision, effective, source
                    ) VALUES (?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?, ?, ?, 1, 1, 'INGEST')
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
                        shard_key,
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
                self._rollback_safe()
                raise

    def retract_shard(
        self,
        shard_id: str,
        expected_lock_rev: int,
    ) -> tuple[int, int]:
        """Retract a late or fouled shard and advance lock_rev atomically."""
        with self._tx_lock:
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
                self._rollback_safe()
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
        with self._tx_lock:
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
                self._rollback_safe()
                raise

    # ------------------------------------------------------------------
    # Effective-shard caliber state machine
    # ------------------------------------------------------------------

    @staticmethod
    def _scope_for_cages(cages: tuple[str, ...]) -> str:
        return SCOPE_REGION if len(set(cages)) > 1 else SCOPE_CAGE

    def _bump_region_caliber_locked(
        self,
        rule_version: int,
        rule_digest: str,
        fence_epoch: int,
        now_utc: int,
    ) -> int:
        self._conn.execute(
            """
            INSERT INTO region_caliber(id, region_revision, rule_version, rule_digest, fence_epoch, caliber_digest, updated_utc)
            VALUES (1, 1, ?, ?, ?, '', ?)
            ON CONFLICT(id) DO UPDATE SET
                region_revision = region_revision + 1,
                rule_version = excluded.rule_version,
                rule_digest = excluded.rule_digest,
                fence_epoch = excluded.fence_epoch,
                updated_utc = excluded.updated_utc
            """,
            (int(rule_version), str(rule_digest), int(fence_epoch), now_utc),
        )
        row = self._conn.execute(
            "SELECT region_revision FROM region_caliber WHERE id = 1"
        ).fetchone()
        return int(row["region_revision"])

    def _bump_cage_calibers_locked(
        self,
        cages: tuple[str, ...],
        rule_version: int,
        rule_digest: str,
        fence_epoch: int,
        now_utc: int,
    ) -> tuple[tuple[str, int], ...]:
        revisions: list[tuple[str, int]] = []
        for cage in dict.fromkeys(cages):
            self._conn.execute(
                """
                INSERT INTO cage_caliber(cage_id, cage_revision, rule_version, rule_digest, fence_epoch, effective_digest, updated_utc)
                VALUES (?, 1, ?, ?, ?, '', ?)
                ON CONFLICT(cage_id) DO UPDATE SET
                    cage_revision = cage_revision + 1,
                    rule_version = excluded.rule_version,
                    rule_digest = excluded.rule_digest,
                    fence_epoch = excluded.fence_epoch,
                    updated_utc = excluded.updated_utc
                """,
                (cage, int(rule_version), str(rule_digest), int(fence_epoch), now_utc),
            )
            row = self._conn.execute(
                "SELECT cage_revision FROM cage_caliber WHERE cage_id = ?", (cage,)
            ).fetchone()
            revisions.append((cage, int(row["cage_revision"])))
        return tuple(revisions)

    def _insert_reconcile_run_locked(
        self,
        *,
        operation: str,
        scope: str,
        affected_cages: tuple[str, ...],
        shard_key: str,
        shard_id: str,
        idempotency_key: str,
        region_revision: int,
        cage_revisions: tuple[tuple[str, int], ...],
        rule_version: int,
        fence_epoch: int,
        applied: bool,
        detail: Mapping[str, Any] | None = None,
        now_utc: int | None = None,
    ) -> int:
        cur = self._conn.execute(
            """
            INSERT INTO reconcile_runs(
                operation, scope, affected_cages_json, shard_key, shard_id,
                idempotency_key, region_revision, cage_revisions_json,
                rule_version, fence_epoch, applied, detail_json, created_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                operation,
                scope,
                json.dumps(list(affected_cages), sort_keys=True),
                shard_key,
                shard_id,
                idempotency_key,
                int(region_revision),
                json.dumps(dict(cage_revisions), sort_keys=True),
                int(rule_version),
                int(fence_epoch),
                1 if applied else 0,
                json.dumps(dict(detail or {}), sort_keys=True),
                now_utc or int(time.time()),
            ),
        )
        return int(cur.lastrowid)

    @_connection_locked
    def get_caliber_snapshot(self) -> CaliberSnapshot:
        """Read the current region and per-cage effective revision tokens."""
        meta = self._conn.execute(
            "SELECT lock_rev, fence_epoch, active_version FROM ledger_meta WHERE id = 1"
        ).fetchone()
        rule_row = self._conn.execute(
            "SELECT rule_digest FROM calibration_rules WHERE version = ?",
            (int(meta["active_version"]),),
        ).fetchone()
        region = self._conn.execute(
            "SELECT region_revision FROM region_caliber WHERE id = 1"
        ).fetchone()
        cage_rows = self._conn.execute(
            "SELECT cage_id, cage_revision FROM cage_caliber ORDER BY cage_id ASC"
        ).fetchall()
        return CaliberSnapshot(
            lock_rev=int(meta["lock_rev"]),
            fence_epoch=int(meta["fence_epoch"]),
            active_version=int(meta["active_version"]),
            rule_digest=str(rule_row["rule_digest"]) if rule_row else "",
            region_revision=int(region["region_revision"]) if region else 1,
            cage_revisions=tuple((str(r["cage_id"]), int(r["cage_revision"])) for r in cage_rows),
        )

    @_connection_locked
    def list_effective_shards(self) -> tuple[ShardCommitRecord, ...]:
        """Return the one effective commit per shard head plus headless legacy ACTIVE rows.

        New-path shards are strictly head-controlled (single contribution per
        ``(cage_id, shard_id)``). Rows written through the legacy
        :meth:`commit_shard` API before a head existed remain visible under the
        original ACTIVE semantics so older callers keep working.
        """
        rows = self._conn.execute(
            """
            SELECT sc.* FROM shard_commits sc
            WHERE sc.status = 'ACTIVE'
              AND (
                    sc.commit_id IN (
                        SELECT head_commit_id FROM shard_heads WHERE status = 'ACTIVE'
                    )
                 OR sc.shard_key NOT IN (SELECT shard_key FROM shard_heads)
              )
            ORDER BY sc.created_utc ASC, sc.commit_id ASC
            """
        ).fetchall()
        return tuple(self._row_to_shard(r) for r in rows)

    @_connection_locked
    def list_shard_versions(self, cage_id: str, shard_id: str) -> tuple[ShardCommitRecord, ...]:
        """Return the full append-only version chain of one shard identity."""
        key = make_shard_key(cage_id, shard_id)
        rows = self._conn.execute(
            "SELECT * FROM shard_commits WHERE shard_key = ? OR (cage_id = ? AND shard_id = ?) "
            "ORDER BY shard_revision ASC, created_utc ASC, commit_id ASC",
            (key, cage_id, shard_id),
        ).fetchall()
        return tuple(self._row_to_shard(r) for r in rows)

    @_connection_locked
    def count_shard_versions(self) -> int:
        """Count every retained shard version (effective, superseded, and retracted)."""
        return int(self._conn.execute("SELECT COUNT(*) FROM shard_commits").fetchone()[0])

    @_connection_locked
    def count_reconcile_runs(self) -> int:
        """Count versioned reconciliation audit rows."""
        return int(self._conn.execute("SELECT COUNT(*) FROM reconcile_runs").fetchone()[0])

    @_connection_locked
    def list_reconcile_runs(self, limit: int = 50) -> tuple[ReconcileRunRecord, ...]:
        """Return the versioned reconciliation audit trail, newest last/first by seq."""
        rows = self._conn.execute(
            "SELECT * FROM reconcile_runs ORDER BY reconcile_seq DESC LIMIT ?",
            (max(1, int(limit)),),
        ).fetchall()
        out: list[ReconcileRunRecord] = []
        for row in reversed(rows):
            try:
                cages = tuple(str(c) for c in json.loads(row["affected_cages_json"]))
            except (ValueError, TypeError):
                cages = ()
            try:
                rev_map = {str(k): int(v) for k, v in json.loads(row["cage_revisions_json"]).items()}
            except (ValueError, TypeError):
                rev_map = {}
            out.append(
                ReconcileRunRecord(
                    reconcile_seq=int(row["reconcile_seq"]),
                    operation=str(row["operation"]),
                    scope=str(row["scope"]),
                    affected_cages=cages,
                    shard_key=str(row["shard_key"]),
                    shard_id=str(row["shard_id"]),
                    idempotency_key=str(row["idempotency_key"]),
                    region_revision=int(row["region_revision"]),
                    cage_revisions=tuple(sorted(rev_map.items())),
                    rule_version=int(row["rule_version"]),
                    fence_epoch=int(row["fence_epoch"]),
                    applied=bool(row["applied"]),
                    detail_json=str(row["detail_json"]),
                    created_utc=int(row["created_utc"]),
                )
            )
        return tuple(out)

    def record_reconcile_check(
        self,
        scope: str,
        affected_cages: tuple[str, ...],
        rule: CalibrationRuleSet,
        detail: Mapping[str, Any] | None = None,
    ) -> int:
        """Append a read-only reconciliation check to the audit ledger."""
        with self._tx_lock:
            snapshot = self.get_caliber_snapshot()
            cage_revisions = tuple(
                (cage, dict(snapshot.cage_revisions).get(cage, 0)) for cage in dict.fromkeys(affected_cages)
            )
            return self._insert_reconcile_run_locked(
                operation="RECONCILE",
                scope=scope,
                affected_cages=tuple(dict.fromkeys(affected_cages)),
                shard_key="",
                shard_id="",
                idempotency_key="",
                region_revision=snapshot.region_revision,
                cage_revisions=cage_revisions,
                rule_version=rule.version,
                fence_epoch=rule.fence_epoch,
                applied=True,
                detail=detail,
            )

    def apply_shard_event(
        self,
        operation: str,
        idempotency_key: str,
        cage_id: str,
        shard_id: str,
        window_epoch: int | None,
        rule_version: int | None,
        payload: Any,
        fold_digest: str,
        expected_lock_rev: int | None = None,
        source: str | None = None,
    ) -> ShardEventResult:
        """Atomically apply INGEST / BACKFILL / RETRACT to the effective shard state machine.

        The whole transition (idempotency lookup, optimistic revision check,
        head replacement/retraction, caliber bumps and audit row) runs in one
        ``BEGIN IMMEDIATE`` transaction guarded by the process write lock, so
        concurrent retract/backfill callers serialize without double counting
        or losing the previous contribution.
        """
        op = str(operation or "").upper()
        if op not in ("INGEST", "BACKFILL", "RETRACT"):
            raise ShardLedgerError(f"unsupported shard event operation: {operation!r}")
        cage_id = str(cage_id or "").strip()
        shard_id = str(shard_id or "").strip()
        if not shard_id:
            raise ShardLedgerError("shard_id cannot be empty")
        if op != "RETRACT" and not cage_id:
            raise ShardLedgerError("cage_id cannot be empty for shard write events")
        if op in ("INGEST", "BACKFILL") and not str(idempotency_key or "").strip():
            raise ShardLedgerError("idempotency_key cannot be empty")
        event_source = source or op

        with self._tx_lock:
            self._begin_immediate()
            try:
                existing = None
                if op != "RETRACT" and idempotency_key.strip():
                    existing = self._conn.execute(
                        "SELECT * FROM shard_commits WHERE idempotency_key = ?",
                        (idempotency_key,),
                    ).fetchone()

                meta = self._conn.execute(
                    "SELECT lock_rev, fence_epoch, active_version FROM ledger_meta WHERE id = 1"
                ).fetchone()
                current_rev = int(meta["lock_rev"])
                active_version = int(meta["active_version"])
                fence_epoch = int(meta["fence_epoch"])
                rule_row = self._conn.execute(
                    "SELECT rule_digest FROM calibration_rules WHERE version = ?",
                    (active_version,),
                ).fetchone()
                rule_digest = str(rule_row["rule_digest"]) if rule_row else ""
                now_utc = int(time.time())

                if existing is not None:
                    record = self._row_to_shard(existing)
                    snapshot = self.get_caliber_snapshot()
                    key = str(existing["shard_key"]) or make_shard_key(existing["cage_id"], existing["shard_id"])
                    head = self._conn.execute(
                        "SELECT * FROM shard_heads WHERE shard_key = ?", (key,)
                    ).fetchone()
                    cages = cages_from_payload(existing["payload_json"]) or (str(existing["cage_id"]),)
                    self._conn.execute("COMMIT")
                    return ShardEventResult(
                        operation=op,
                        applied=False,
                        deduplicated=True,
                        reconcile_seq=0,
                        lock_rev=current_rev,
                        region_revision=snapshot.region_revision,
                        scope=self._scope_for_cages(tuple(cages)),
                        affected_cages=tuple(dict.fromkeys(cages)),
                        cage_revisions=tuple(snapshot.cage_revisions),
                        shard_key=key,
                        cage_id=str(existing["cage_id"]),
                        shard_id=str(existing["shard_id"]),
                        revision=int(existing["shard_revision"] or 1),
                        head_commit_id=str(head["head_commit_id"]) if head else str(existing["commit_id"]),
                        previous_head_commit_id=None,
                        retracted_count=0,
                        superseded_count=0,
                        record=record,
                        rule_version=int(existing["rule_version"]),
                        fence_epoch=fence_epoch,
                    )

                if expected_lock_rev is not None and current_rev != int(expected_lock_rev):
                    raise OptimisticLockConflictError(
                        f"lock_rev mismatch on {op.lower()} event: "
                        f"expected {expected_lock_rev}, actual {current_rev}"
                    )

                if op == "RETRACT":
                    return self._retract_event_locked(
                        cage_id=cage_id,
                        shard_id=shard_id,
                        current_rev=current_rev,
                        fence_epoch=fence_epoch,
                        active_version=active_version,
                        rule_digest=rule_digest,
                        now_utc=now_utc,
                    )

                if int(rule_version) != active_version:
                    raise CalibrationVersionError(
                        f"stale shard rule_version {rule_version}; active version is {active_version}"
                    )
                return self._write_event_locked(
                    op=op,
                    event_source=event_source,
                    idempotency_key=idempotency_key,
                    cage_id=cage_id,
                    shard_id=shard_id,
                    window_epoch=int(window_epoch or 0),
                    rule_version=int(rule_version),
                    rule_digest=rule_digest,
                    fence_epoch=fence_epoch,
                    payload=payload,
                    fold_digest=str(fold_digest or ""),
                    current_rev=current_rev,
                    now_utc=now_utc,
                )
            except Exception:
                self._rollback_safe()
                raise

    def _retract_event_locked(
        self,
        *,
        cage_id: str,
        shard_id: str,
        current_rev: int,
        fence_epoch: int,
        active_version: int,
        rule_digest: str,
        now_utc: int,
    ) -> ShardEventResult:
        resolved_cage = cage_id
        key = make_shard_key(cage_id, shard_id) if cage_id else ""
        head = None
        if key:
            head = self._conn.execute(
                "SELECT * FROM shard_heads WHERE shard_key = ?", (key,)
            ).fetchone()
        if head is None and not cage_id:
            head = self._conn.execute(
                "SELECT * FROM shard_heads WHERE shard_id = ? ORDER BY updated_utc DESC LIMIT 1",
                (shard_id,),
            ).fetchone()
            if head is not None:
                key = str(head["shard_key"])
                resolved_cage = str(head["cage_id"])

        retracted_count = 0
        previous_head_id: str | None = None
        affected: tuple[str, ...] = ()
        target_row: sqlite3.Row | None = None

        if head is not None and str(head["status"]) == STATUS_ACTIVE:
            previous_head_id = str(head["head_commit_id"])
            target_row = self._conn.execute(
                "SELECT * FROM shard_commits WHERE commit_id = ?", (previous_head_id,)
            ).fetchone()
            cur = self._conn.execute(
                "UPDATE shard_commits SET status = ?, effective = 0 WHERE commit_id = ? AND status = ?",
                (STATUS_RETRACTED, previous_head_id, STATUS_ACTIVE),
            )
            retracted_count = int(cur.rowcount)
            cages = cages_from_payload(target_row["payload_json"]) if target_row else ()
            affected = tuple(dict.fromkeys(cages or (str(head["cage_id"]),)))
            self._conn.execute(
                "UPDATE shard_heads SET status = ?, operation = 'RETRACT', lock_rev = ?, updated_utc = ? "
                "WHERE shard_key = ?",
                (STATUS_RETRACTED, current_rev + 1, now_utc, key),
            )
        else:
            # Headless / legacy path: retract every ACTIVE row matching the shard identity.
            sql = "SELECT * FROM shard_commits WHERE shard_id = ? AND status = ?"
            params: list[Any] = [shard_id, STATUS_ACTIVE]
            if cage_id:
                sql += " AND cage_id = ?"
                params.append(cage_id)
            legacy_rows = self._conn.execute(sql, params).fetchall()
            for row in legacy_rows:
                self._conn.execute(
                    "UPDATE shard_commits SET status = ?, effective = 0 WHERE commit_id = ?",
                    (STATUS_RETRACTED, row["commit_id"]),
                )
            retracted_count = len(legacy_rows)
            if legacy_rows:
                latest = sorted(
                    legacy_rows,
                    key=lambda r: (int(r["created_utc"]), str(r["commit_id"])),
                )[-1]
                target_row = latest
                key = str(latest["shard_key"]) or make_shard_key(latest["cage_id"], latest["shard_id"])
                resolved_cage = str(latest["cage_id"])
                previous_head_id = str(latest["commit_id"])
                cages = cages_from_payload(latest["payload_json"])
                affected = tuple(dict.fromkeys(cages or (resolved_cage,)))
                revision = max(int(r["shard_revision"] or 1) for r in legacy_rows)
                self._conn.execute(
                    """
                    INSERT INTO shard_heads(
                        shard_key, cage_id, shard_id, head_commit_id, revision,
                        status, operation, lock_rev, updated_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, 'RETRACT', ?, ?)
                    ON CONFLICT(shard_key) DO UPDATE SET
                        cage_id = excluded.cage_id,
                        shard_id = excluded.shard_id,
                        head_commit_id = excluded.head_commit_id,
                        revision = excluded.revision,
                        status = excluded.status,
                        operation = 'RETRACT',
                        lock_rev = excluded.lock_rev,
                        updated_utc = excluded.updated_utc
                    """,
                    (
                        key,
                        latest["cage_id"],
                        latest["shard_id"],
                        latest["commit_id"],
                        revision,
                        STATUS_RETRACTED,
                        current_rev + 1,
                        now_utc,
                    ),
                )

        if retracted_count <= 0:
            # Idempotent no-op retract: keep the ledger revision and caliber unchanged.
            snapshot = self.get_caliber_snapshot()
            self._conn.execute("COMMIT")
            return ShardEventResult(
                operation="RETRACT",
                applied=False,
                deduplicated=False,
                reconcile_seq=0,
                lock_rev=current_rev,
                region_revision=snapshot.region_revision,
                scope=SCOPE_CAGE,
                affected_cages=(),
                cage_revisions=tuple(snapshot.cage_revisions),
                shard_key=key,
                cage_id=resolved_cage,
                shard_id=shard_id,
                revision=int(head["revision"]) if head is not None else 0,
                head_commit_id=str(head["head_commit_id"]) if head is not None else None,
                previous_head_commit_id=None,
                retracted_count=0,
                superseded_count=0,
                record=self._row_to_shard(target_row) if target_row is not None else None,
                rule_version=active_version,
                fence_epoch=fence_epoch,
            )

        new_rev = current_rev + 1
        cage_revisions = self._bump_cage_calibers_locked(
            affected, active_version, rule_digest, fence_epoch, now_utc
        )
        region_revision = self._bump_region_caliber_locked(
            active_version, rule_digest, fence_epoch, now_utc
        )
        scope = self._scope_for_cages(affected)
        seq = self._insert_reconcile_run_locked(
            operation="RETRACT",
            scope=scope,
            affected_cages=affected,
            shard_key=key,
            shard_id=shard_id,
            idempotency_key="",
            region_revision=region_revision,
            cage_revisions=cage_revisions,
            rule_version=active_version,
            fence_epoch=fence_epoch,
            applied=True,
            detail={"retracted_count": retracted_count, "previous_head_commit_id": previous_head_id},
            now_utc=now_utc,
        )
        self._conn.execute("UPDATE ledger_meta SET lock_rev = ? WHERE id = 1", (new_rev,))
        self._conn.execute("COMMIT")
        return ShardEventResult(
            operation="RETRACT",
            applied=True,
            deduplicated=False,
            reconcile_seq=seq,
            lock_rev=new_rev,
            region_revision=region_revision,
            scope=scope,
            affected_cages=affected,
            cage_revisions=cage_revisions,
            shard_key=key,
            cage_id=resolved_cage,
            shard_id=shard_id,
            revision=int(head["revision"]) if head is not None else (
                int(target_row["shard_revision"] or 1) if target_row is not None else 1
            ),
            head_commit_id=previous_head_id,
            previous_head_commit_id=previous_head_id,
            retracted_count=retracted_count,
            superseded_count=0,
            record=self._row_to_shard(target_row) if target_row is not None else None,
            rule_version=active_version,
            fence_epoch=fence_epoch,
        )

    def _write_event_locked(
        self,
        *,
        op: str,
        event_source: str,
        idempotency_key: str,
        cage_id: str,
        shard_id: str,
        window_epoch: int,
        rule_version: int,
        rule_digest: str,
        fence_epoch: int,
        payload: Any,
        fold_digest: str,
        current_rev: int,
        now_utc: int,
    ) -> ShardEventResult:
        key = make_shard_key(cage_id, shard_id)
        head = self._conn.execute(
            "SELECT * FROM shard_heads WHERE shard_key = ?", (key,)
        ).fetchone()
        prior_rows = self._conn.execute(
            "SELECT shard_revision FROM shard_commits WHERE shard_key = ?", (key,)
        ).fetchall()
        max_revision = max((int(r["shard_revision"] or 1) for r in prior_rows), default=0)
        head_revision = int(head["revision"]) if head is not None else 0
        new_revision = max(max_revision, head_revision) + 1

        previous_head_id: str | None = str(head["head_commit_id"]) if head is not None else None
        superseded_count = 0
        if head is not None and str(head["status"]) == STATUS_ACTIVE:
            cur = self._conn.execute(
                "UPDATE shard_commits SET status = ?, effective = 0 WHERE commit_id = ? AND status = ?",
                (STATUS_SUPERSEDED, previous_head_id, STATUS_ACTIVE),
            )
            superseded_count = int(cur.rowcount)
        else:
            # Repair any headless duplicate ACTIVE rows for the same shard identity so a
            # backfill leaves exactly one effective contribution.
            cur = self._conn.execute(
                "UPDATE shard_commits SET status = ?, effective = 0 WHERE shard_key = ? AND status = ?",
                (STATUS_SUPERSEDED, key, STATUS_ACTIVE),
            )
            superseded_count = int(cur.rowcount)
            if previous_head_id is None:
                previous_head_id = None

        commit_id = f"cmt-{uuid.uuid4().hex[:12]}"
        payload_json = json.dumps(payload, sort_keys=True)
        self._conn.execute(
            """
            INSERT INTO shard_commits(
                commit_id, idempotency_key, cage_id, shard_id, window_epoch,
                rule_version, status, payload_json, fold_digest, created_utc,
                shard_revision, shard_key, effective, source, supersedes_commit_id
            ) VALUES (?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?, ?, ?, ?, 1, ?, ?)
            """,
            (
                commit_id,
                idempotency_key,
                cage_id,
                shard_id,
                window_epoch,
                rule_version,
                payload_json,
                fold_digest,
                now_utc,
                new_revision,
                key,
                event_source,
                previous_head_id,
            ),
        )
        self._conn.execute(
            """
            INSERT INTO shard_heads(
                shard_key, cage_id, shard_id, head_commit_id, revision,
                status, operation, lock_rev, updated_utc
            ) VALUES (?, ?, ?, ?, ?, 'ACTIVE', ?, ?, ?)
            ON CONFLICT(shard_key) DO UPDATE SET
                cage_id = excluded.cage_id,
                shard_id = excluded.shard_id,
                head_commit_id = excluded.head_commit_id,
                revision = excluded.revision,
                status = 'ACTIVE',
                operation = excluded.operation,
                lock_rev = excluded.lock_rev,
                updated_utc = excluded.updated_utc
            """,
            (key, cage_id, shard_id, commit_id, new_revision, op, current_rev + 1, now_utc),
        )

        payload_cages = cages_from_payload(payload)
        affected = tuple(dict.fromkeys(payload_cages or (cage_id,)))
        cage_revisions = self._bump_cage_calibers_locked(
            affected, rule_version, rule_digest, fence_epoch, now_utc
        )
        region_revision = self._bump_region_caliber_locked(
            rule_version, rule_digest, fence_epoch, now_utc
        )
        scope = self._scope_for_cages(affected)
        seq = self._insert_reconcile_run_locked(
            operation=op,
            scope=scope,
            affected_cages=affected,
            shard_key=key,
            shard_id=shard_id,
            idempotency_key=idempotency_key,
            region_revision=region_revision,
            cage_revisions=cage_revisions,
            rule_version=rule_version,
            fence_epoch=fence_epoch,
            applied=True,
            detail={
                "commit_id": commit_id,
                "shard_revision": new_revision,
                "superseded_count": superseded_count,
                "supersedes_commit_id": previous_head_id,
            },
            now_utc=now_utc,
        )
        new_lock_rev = current_rev + 1
        self._conn.execute("UPDATE ledger_meta SET lock_rev = ? WHERE id = 1", (new_lock_rev,))
        self._conn.execute("COMMIT")
        row = self._conn.execute(
            "SELECT * FROM shard_commits WHERE commit_id = ?", (commit_id,)
        ).fetchone()
        return ShardEventResult(
            operation=op,
            applied=True,
            deduplicated=False,
            reconcile_seq=seq,
            lock_rev=new_lock_rev,
            region_revision=region_revision,
            scope=scope,
            affected_cages=affected,
            cage_revisions=cage_revisions,
            shard_key=key,
            cage_id=cage_id,
            shard_id=shard_id,
            revision=new_revision,
            head_commit_id=commit_id,
            previous_head_commit_id=previous_head_id,
            retracted_count=0,
            superseded_count=superseded_count,
            record=self._row_to_shard(row),
            rule_version=rule_version,
            fence_epoch=fence_epoch,
        )

    @_connection_locked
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
