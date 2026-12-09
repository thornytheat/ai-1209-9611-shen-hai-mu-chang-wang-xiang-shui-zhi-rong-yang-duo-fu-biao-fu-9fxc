"""Contracts for effective-shard reconciliation, boundary decisions, and catch-up SLA."""

from __future__ import annotations

from dataclasses import dataclass, field


class EffectiveReconcileError(RuntimeError):
    """Raised when effective-shard reconciliation cannot produce a consistent view."""


#: Mutation kinds that drive the effective-shard state machine.
EVENT_INGEST = "INGEST"
EVENT_BACKFILL = "BACKFILL"
EVENT_RETRACT = "RETRACT"
EVENT_RECONCILE = "RECONCILE"
EVENT_RULE_VERSION = "RULE_VERSION"

#: Effective boundary scopes.
SCOPE_CAGE = "CAGE"
SCOPE_REGION = "REGION"

#: Performance contracts from the task specification.
CATCH_UP_ITEM_BUDGET = 1000
CATCH_UP_TIME_BUDGET_SECONDS = 2.0
CATCH_UP_MEMORY_BUDGET_BYTES = 4 * 1024 * 1024  # 4 MiB of traced working memory


@dataclass(frozen=True)
class BoundaryDecision:
    """Determined blast radius of one ledger mutation.

    A ``CAGE`` decision only bumps that cage's effective revision; every other
    cage keeps serving its cached caliber. A ``REGION`` decision (multi-cage
    shard, cross-cage result, or calibration rule version change) advances the
    region caliber and fences the whole region to the new reading set.
    """

    operation: str
    scope: str
    reason: str
    shard_id: str = ""
    cage_id: str = ""
    affected_cages: tuple[str, ...] = ()
    cage_revisions: dict[str, int] = field(default_factory=dict)
    region_revision: int = 1
    lock_rev: int = 1
    reconcile_seq: int = 0
    rule_version: int = 1
    rule_digest: str = ""
    fence_epoch: int = 1
    applied: bool = True
    deduplicated: bool = False


@dataclass(frozen=True)
class BloomWarning:
    """Per-cage algal-bloom warning recomputed from the effective shard caliber."""

    cage_id: str
    raw_spike_logit: float
    bloom_probability: float
    softmax_share: float
    attenuation_factor: float
    flagged_anomalous: bool
    retract_recommended: bool


@dataclass(frozen=True)
class CageEffectiveView:
    """Serve-ready effective fold + bloom warning for one cage."""

    cage_id: str
    cage_revision: int
    rule_version: int
    rule_digest: str
    fence_epoch: int
    effective_shard_count: int
    active_count: int
    masked_count: int
    total_weight: float
    do_mean: float
    do_variance: float
    salinity_delta: float
    current_delta: float
    oxygen_flux: float
    fold_digest: str
    available: bool
    warnings: tuple[BloomWarning, ...] = ()

    def to_dict(self) -> dict[str, object]:
        """JSON-serializable view (warnings as plain dicts)."""
        return {
            "cage_id": self.cage_id,
            "cage_revision": self.cage_revision,
            "rule_version": self.rule_version,
            "rule_digest": self.rule_digest,
            "fence_epoch": self.fence_epoch,
            "effective_shard_count": self.effective_shard_count,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "total_weight": self.total_weight,
            "do_mean": self.do_mean,
            "do_variance": self.do_variance,
            "salinity_delta": self.salinity_delta,
            "current_delta": self.current_delta,
            "oxygen_flux": self.oxygen_flux,
            "fold_digest": self.fold_digest,
            "available": self.available,
            "warnings": [
                {
                    "cage_id": w.cage_id,
                    "raw_spike_logit": w.raw_spike_logit,
                    "bloom_probability": w.bloom_probability,
                    "softmax_share": w.softmax_share,
                    "attenuation_factor": w.attenuation_factor,
                    "flagged_anomalous": w.flagged_anomalous,
                    "retract_recommended": w.retract_recommended,
                }
                for w in self.warnings
            ],
        }


@dataclass(frozen=True)
class RegionEffectiveView:
    """Region-wide effective fold, cross-cage bloom warnings, and caliber version."""

    region_revision: int
    lock_rev: int
    rule_version: int
    rule_digest: str
    fence_epoch: int
    effective_shard_count: int
    caliber_excluded_shard_count: int
    active_count: int
    masked_count: int
    total_weight: float
    global_do_mean: float
    global_do_variance: float
    global_salinity_delta: float
    global_current_delta: float
    global_oxygen_flux: float
    fold_digest: str
    anomalous_cage_count: int
    effective_attenuation: float
    available: bool
    cage_views: tuple[CageEffectiveView, ...] = ()
    warnings: tuple[BloomWarning, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "region_revision": self.region_revision,
            "lock_rev": self.lock_rev,
            "rule_version": self.rule_version,
            "rule_digest": self.rule_digest,
            "fence_epoch": self.fence_epoch,
            "effective_shard_count": self.effective_shard_count,
            "caliber_excluded_shard_count": self.caliber_excluded_shard_count,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "total_weight": self.total_weight,
            "global_do_mean": self.global_do_mean,
            "global_do_variance": self.global_do_variance,
            "global_salinity_delta": self.global_salinity_delta,
            "global_current_delta": self.global_current_delta,
            "global_oxygen_flux": self.global_oxygen_flux,
            "fold_digest": self.fold_digest,
            "anomalous_cage_count": self.anomalous_cage_count,
            "effective_attenuation": self.effective_attenuation,
            "available": self.available,
            "cages": [c.to_dict() for c in self.cage_views],
            "warnings": [
                {
                    "cage_id": w.cage_id,
                    "raw_spike_logit": w.raw_spike_logit,
                    "bloom_probability": w.bloom_probability,
                    "softmax_share": w.softmax_share,
                    "attenuation_factor": w.attenuation_factor,
                    "flagged_anomalous": w.flagged_anomalous,
                    "retract_recommended": w.retract_recommended,
                }
                for w in self.warnings
            ],
        }


@dataclass(frozen=True)
class ReconciliationReport:
    """Full result of applying one event (or a read-only reconcile) and replaying outputs."""

    boundary: BoundaryDecision | None
    region: RegionEffectiveView
    active_shard_count: int
    shard_version_count: int
    reconcile_run_seq: int
    duration_seconds: float

    def to_dict(self) -> dict[str, object]:
        return {
            "boundary": (
                {
                    "operation": self.boundary.operation,
                    "scope": self.boundary.scope,
                    "reason": self.boundary.reason,
                    "shard_id": self.boundary.shard_id,
                    "cage_id": self.boundary.cage_id,
                    "affected_cages": list(self.boundary.affected_cages),
                    "cage_revisions": dict(self.boundary.cage_revisions),
                    "region_revision": self.boundary.region_revision,
                    "lock_rev": self.boundary.lock_rev,
                    "reconcile_seq": self.boundary.reconcile_seq,
                    "rule_version": self.boundary.rule_version,
                    "rule_digest": self.boundary.rule_digest,
                    "fence_epoch": self.boundary.fence_epoch,
                    "applied": self.boundary.applied,
                    "deduplicated": self.boundary.deduplicated,
                }
                if self.boundary is not None
                else None
            ),
            "region": self.region.to_dict(),
            "active_shard_count": self.active_shard_count,
            "shard_version_count": self.shard_version_count,
            "reconcile_run_seq": self.reconcile_run_seq,
            "duration_seconds": round(self.duration_seconds, 6),
        }


@dataclass(frozen=True)
class CatchUpReport:
    """Streaming catch-up probe result checked against the 2 s / 4 MiB SLA."""

    items: int
    micro_batch_size: int
    shard_count: int
    elapsed_seconds: float
    peak_memory_bytes: int
    peak_memory_mib: float
    time_budget_seconds: float
    memory_budget_bytes: int
    within_time_budget: bool
    within_memory_budget: bool
    passed: bool
    fold_digest: str
    active_count: int

    def to_dict(self) -> dict[str, object]:
        return {
            "items": self.items,
            "micro_batch_size": self.micro_batch_size,
            "shard_count": self.shard_count,
            "elapsed_seconds": round(self.elapsed_seconds, 6),
            "peak_memory_bytes": self.peak_memory_bytes,
            "peak_memory_mib": round(self.peak_memory_mib, 4),
            "time_budget_seconds": self.time_budget_seconds,
            "memory_budget_mib": self.memory_budget_bytes / (1024 * 1024),
            "within_time_budget": self.within_time_budget,
            "within_memory_budget": self.within_memory_budget,
            "passed": self.passed,
            "fold_digest": self.fold_digest,
            "active_count": self.active_count,
        }
