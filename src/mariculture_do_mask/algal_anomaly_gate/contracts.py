"""Data contracts for algal-bloom spike gating and stale calibration fences."""

from __future__ import annotations

from dataclasses import dataclass, field


class AlgalFenceError(RuntimeError):
    """Raised when an anomaly gate fence is evaluated against a stale rule epoch."""


@dataclass(frozen=True)
class AlgalFenceState:
    """Running algal-bloom baseline bound to one calibration rule epoch."""

    rule_version: int
    rule_digest: str
    fence_epoch: int
    baseline_flux: float = 0.0
    ewma_bloom_score: float = 0.0
    evaluated_cages: int = 0


@dataclass(frozen=True)
class CageBloomAssessment:
    """Per-cage bloom risk evaluation and attenuation decision."""

    cage_id: str
    raw_spike_logit: float
    bloom_probability: float
    softmax_share: float
    attenuation_factor: float
    flagged_anomalous: bool
    retract_recommended: bool


@dataclass(frozen=True)
class AlgalGateDecision:
    """Batch-level anomaly gating decision and updated calibration fence."""

    rule_version: int
    rule_digest: str
    fence_epoch: int
    effective_attenuation: float
    log_partition_score: float
    anomalous_cage_count: int
    fence_was_reset: bool
    updated_fence: AlgalFenceState
    assessments: tuple[CageBloomAssessment, ...] = field(default_factory=tuple)
