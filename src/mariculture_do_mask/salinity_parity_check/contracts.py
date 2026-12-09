"""Data contracts for multi-topology parity verification and memory benchmarks."""

from __future__ import annotations

from dataclasses import dataclass, field


class ParityCheckError(AssertionError):
    """Raised when multi-topology reductions diverge beyond numerical tolerance."""


@dataclass(frozen=True)
class TopologySnapshot:
    """Fold and parameter output captured from one execution topology."""

    topology_name: str
    active_count: int
    total_weight: float
    global_do_mean: float
    global_do_variance: float
    global_oxygen_flux: float
    fold_digest: str
    respiration_rate: float
    salinity_coef: float
    current_coef: float


@dataclass(frozen=True)
class TopologyParityReport:
    """Cross-topology comparison across single, micro, full, shuffle, and shard modes."""

    all_matched: bool
    all_digests_matched: bool
    max_flux_diff: float
    max_param_diff: float
    snapshots: tuple[TopologySnapshot, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class LinearBenchReport:
    """Throughput and tracemalloc peak memory report for scaling verification."""

    items: int
    micro_batch_size: int
    elapsed_seconds: float
    throughput_items_per_sec: float
    peak_memory_kib: float
    half_scale_peak_kib: float
    memory_growth_ratio: float
    fold_digest: str


@dataclass(frozen=True)
class FaultScenarioReport:
    """Structured audit summary of fault-replay verification checks."""

    passed: bool
    checks: dict[str, bool] = field(default_factory=dict)
    details: dict[str, str] = field(default_factory=dict)
