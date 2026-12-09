"""Data contracts for zero-weight buoy filtering and centered moment scaling."""

from __future__ import annotations

from dataclasses import dataclass, field


class ZeroWeightFilterError(ValueError):
    """Raised when invalid filter parameters or rule constraints are supplied."""


@dataclass(frozen=True)
class MetricMomentStats:
    """Weighted moment summary for one physical sensor channel."""

    active_count: int
    total_weight: float
    mean: float
    variance: float
    std_safe: float
    constant_channel: bool


@dataclass(frozen=True)
class FilteredBuoyVector:
    """Masked and scaled feature vector for a single buoy slot."""

    cage_id: str
    buoy_id: str
    observed_utc: int
    tidal_epoch: int
    seq_no: int
    weight: float
    active_mask: float
    do_centered: float
    salinity_delta: float
    current_delta: float
    do_zscore: float
    raw_do: float
    raw_salinity: float
    raw_current: float
    exclusion_reason: str = ""

    @property
    def canonical_key(self) -> tuple[str, int, str, int]:
        """Canonical sort key shared across batch reduction stages."""
        return (self.cage_id, self.observed_utc, self.buoy_id, self.seq_no)


@dataclass(frozen=True)
class FilteredBatchSummary:
    """Output of masking, moment estimation, and rule-bound scaling."""

    rule_version: int
    rule_digest: str
    fence_epoch: int
    active_count: int
    masked_count: int
    total_weight: float
    empty_degraded: bool
    do_stats: MetricMomentStats
    salinity_stats: MetricMomentStats
    current_stats: MetricMomentStats
    vectors: tuple[FilteredBuoyVector, ...] = field(default_factory=tuple)
