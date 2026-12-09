"""Data contracts for deterministic oxygen-flux folding across cages and shards."""

from __future__ import annotations

from dataclasses import dataclass, field


class OxygenFoldError(ValueError):
    """Raised when fold inputs carry mismatched rule versions or invalid digests."""


@dataclass(frozen=True)
class CageAccumulatorRecord:
    """High-precision serialized accumulator state for a single cage or global fold."""

    cage_id: str
    active_count: int
    masked_count: int
    sum_weight_dec: str
    sum_do_dec: str
    sum_do_sq_dec: str
    sum_sal_delta_dec: str
    sum_cur_delta_dec: str
    sum_flux_dec: str


@dataclass(frozen=True)
class CageFluxFold:
    """Reduced physical features for one aquaculture cage."""

    cage_id: str
    active_count: int
    masked_count: int
    total_weight: float
    weighted_do_mean: float
    weighted_do_variance: float
    weighted_salinity_delta: float
    weighted_current_delta: float
    weighted_oxygen_flux: float


@dataclass(frozen=True)
class OxygenFoldResult:
    """Deterministic fold output invariant to shuffle, micro-batching, and sharding."""

    rule_version: int
    rule_digest: str
    fence_epoch: int
    active_count: int
    masked_count: int
    total_weight: float
    global_do_mean: float
    global_do_variance: float
    global_salinity_delta: float
    global_current_delta: float
    global_oxygen_flux: float
    empty_degraded: bool
    fold_digest: str
    cage_folds: tuple[CageFluxFold, ...] = field(default_factory=tuple)
    accumulators: tuple[CageAccumulatorRecord, ...] = field(default_factory=tuple)

    def to_payload(self) -> dict[str, object]:
        """Serialize accumulators and metadata for WAL persistence."""
        return {
            "rule_version": self.rule_version,
            "rule_digest": self.rule_digest,
            "fence_epoch": self.fence_epoch,
            "fold_digest": self.fold_digest,
            "accumulators": [
                {
                    "cage_id": acc.cage_id,
                    "active_count": acc.active_count,
                    "masked_count": acc.masked_count,
                    "sum_weight_dec": acc.sum_weight_dec,
                    "sum_do_dec": acc.sum_do_dec,
                    "sum_do_sq_dec": acc.sum_do_sq_dec,
                    "sum_sal_delta_dec": acc.sum_sal_delta_dec,
                    "sum_cur_delta_dec": acc.sum_cur_delta_dec,
                    "sum_flux_dec": acc.sum_flux_dec,
                }
                for acc in self.accumulators
            ],
        }
