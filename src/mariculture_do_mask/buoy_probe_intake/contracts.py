"""Data contracts for buoy probe intake and tidal window slicing."""

from __future__ import annotations

from dataclasses import dataclass, field


class IntakeValidationError(ValueError):
    """Raised when an incoming buoy telemetry payload violates structural rules."""


@dataclass(frozen=True)
class BuoyReadingInput:
    """Raw sensor reading emitted by a cage-mounted oceanographic buoy."""

    cage_id: str
    buoy_id: str
    observed_at: str
    seq_no: int
    dissolved_oxygen: float | None
    salinity: float | None
    current_speed: float | None
    weight: float = 1.0
    moored: bool = True
    biofouled: bool = False
    is_padding: bool = False


@dataclass(frozen=True)
class TidalSliceConfig:
    """Windowing and sentinel configuration for buoy intake normalization."""

    window_seconds: int = 3600
    window_end_utc: int = 2_000_000_000
    max_slots_per_cage: int = 16
    missing_sentinels: tuple[float, ...] = (-999.0, -9999.0)


@dataclass(frozen=True)
class NormalizedBuoySample:
    """UTC-normalized sample annotated with slot activity and canonical sort key."""

    cage_id: str
    buoy_id: str
    observed_utc: int
    tidal_epoch: int
    seq_no: int
    dissolved_oxygen: float
    salinity: float
    current_speed: float
    weight: float
    slot_active: bool
    exclusion_reason: str = ""

    @property
    def canonical_key(self) -> tuple[str, int, str, int]:
        """Deterministic ordering key across cages, timestamps, buoys, and sequences."""
        return (self.cage_id, self.observed_utc, self.buoy_id, self.seq_no)


@dataclass(frozen=True)
class IntakeBatchResult:
    """Output of normalizing and micro-batching a raw buoy telemetry batch."""

    window_end_utc: int
    accepted: tuple[NormalizedBuoySample, ...] = field(default_factory=tuple)
    excluded: tuple[NormalizedBuoySample, ...] = field(default_factory=tuple)
    micro_batches: tuple[tuple[NormalizedBuoySample, ...], ...] = field(default_factory=tuple)
    future_rejected_count: int = 0
    padding_slot_count: int = 0
    timezone_variants_normalized: int = 0

    @property
    def all_samples(self) -> tuple[NormalizedBuoySample, ...]:
        """Combined tuple of active and masked samples preserving batch layout."""
        return self.accepted + self.excluded
