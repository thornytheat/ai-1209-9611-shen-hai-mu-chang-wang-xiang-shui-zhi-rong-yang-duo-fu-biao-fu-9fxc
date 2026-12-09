"""Data contracts for the SQLite WAL cage calibration ledger."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Mapping


class ShardLedgerError(RuntimeError):
    """Base error raised by the aquaculture WAL persistence layer."""


class OptimisticLockConflictError(ShardLedgerError):
    """Raised when expected_lock_rev does not match the committed ledger revision."""


class CalibrationVersionError(ShardLedgerError):
    """Raised when an operation references an inactive or unknown rule version."""


@dataclass(frozen=True)
class CalibrationRuleSet:
    """Versioned sensor scaling, training, and anomaly gate calibration parameters."""

    version: int
    rule_digest: str
    do_floor_mg_l: float = 0.0
    do_ceiling_mg_l: float = 24.0
    salinity_ref_psu: float = 33.5
    current_ref_mps: float = 0.45
    variance_eps: float = 1e-12
    learning_rate: float = 0.08
    tidal_decay: float = 0.96
    max_grad_norm: float = 2.5
    bloom_gate_threshold: float = 0.65
    bloom_attenuation: float = 0.35
    fence_epoch: int = 1

    def to_param_dict(self) -> dict[str, float]:
        """Serialize numerical rule parameters in canonical key order."""
        return {
            "bloom_attenuation": float(self.bloom_attenuation),
            "bloom_gate_threshold": float(self.bloom_gate_threshold),
            "current_ref_mps": float(self.current_ref_mps),
            "do_ceiling_mg_l": float(self.do_ceiling_mg_l),
            "do_floor_mg_l": float(self.do_floor_mg_l),
            "learning_rate": float(self.learning_rate),
            "max_grad_norm": float(self.max_grad_norm),
            "salinity_ref_psu": float(self.salinity_ref_psu),
            "tidal_decay": float(self.tidal_decay),
            "variance_eps": float(self.variance_eps),
        }


def compute_rule_digest(params: Mapping[str, float]) -> str:
    """Compute a deterministic 16-char digest from canonical rule parameters."""
    canonical = json.dumps({k: float(params[k]) for k in sorted(params)}, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class ShardCommitRecord:
    """Persisted shard submission entry in the WAL ledger."""

    commit_id: str
    idempotency_key: str
    cage_id: str
    shard_id: str
    window_epoch: int
    rule_version: int
    status: str
    payload_json: str
    fold_digest: str
    created_utc: int
    shard_revision: int = 1
    shard_key: str = ""
    effective: bool = True
    source: str = "INGEST"
    supersedes_commit_id: str | None = None


@dataclass(frozen=True)
class ShardCommitOutcome:
    """Result of committing a shard, indicating whether it was deduplicated."""

    record: ShardCommitRecord
    deduplicated: bool
    lock_rev: int


@dataclass(frozen=True)
class CheckpointSnapshot:
    """Respiration-rate parameter checkpoint bound to a calibration version and epoch."""

    checkpoint_id: int
    rule_version: int
    rule_digest: str
    fence_epoch: int
    lock_rev: int
    respiration_rate: float
    salinity_coef: float
    current_coef: float
    momentum_json: str
    active: bool
    created_utc: int


@dataclass(frozen=True)
class LedgerStateSnapshot:
    """Complete read-consistent view of the WAL calibration ledger."""

    lock_rev: int
    fence_epoch: int
    active_rule: CalibrationRuleSet
    active_shards: tuple[ShardCommitRecord, ...] = field(default_factory=tuple)
    retracted_shards: tuple[ShardCommitRecord, ...] = field(default_factory=tuple)
    latest_checkpoint: CheckpointSnapshot | None = None
    journal_mode: str = "wal"


@dataclass(frozen=True)
class CaliberSnapshot:
    """Effective-caliber versions: one region caliber plus per-cage revisions."""

    lock_rev: int
    fence_epoch: int
    active_version: int
    rule_digest: str
    region_revision: int
    cage_revisions: tuple[tuple[str, int], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class ShardEventResult:
    """Atomic result of an effective-shard write/retract state-machine event."""

    operation: str
    applied: bool
    deduplicated: bool
    reconcile_seq: int
    lock_rev: int
    region_revision: int
    scope: str
    affected_cages: tuple[str, ...]
    cage_revisions: tuple[tuple[str, int], ...]
    shard_key: str
    cage_id: str
    shard_id: str
    revision: int
    head_commit_id: str | None
    previous_head_commit_id: str | None
    retracted_count: int
    superseded_count: int
    record: ShardCommitRecord | None
    rule_version: int
    fence_epoch: int


@dataclass(frozen=True)
class ReconcileRunRecord:
    """Append-only audit row of a boundary-classified reconciliation event."""

    reconcile_seq: int
    operation: str
    scope: str
    affected_cages: tuple[str, ...]
    shard_key: str
    shard_id: str
    idempotency_key: str
    region_revision: int
    cage_revisions: tuple[tuple[str, int], ...]
    rule_version: int
    fence_epoch: int
    applied: bool
    detail_json: str
    created_utc: int
