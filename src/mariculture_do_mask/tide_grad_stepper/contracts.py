"""Data contracts for respiration-rate gradient stepping and momentum state."""

from __future__ import annotations

from dataclasses import dataclass


class StaleCalibrationStateError(RuntimeError):
    """Raised when accumulated momentum or gradients belong to a superseded rule."""


@dataclass(frozen=True)
class RespirationModelState:
    """Parameters and tidal momentum bound to a specific calibration version and epoch."""

    respiration_rate: float = 0.65
    salinity_coef: float = 0.12
    current_coef: float = 0.28
    mom_resp: float = 0.0
    mom_sal: float = 0.0
    mom_cur: float = 0.0
    step_count: int = 0
    rule_version: int = 1
    rule_digest: str = ""
    fence_epoch: int = 1


@dataclass(frozen=True)
class GradientAccumState:
    """Pending gradient accumulator aligned with a single calibration rule epoch."""

    rule_version: int
    rule_digest: str
    fence_epoch: int
    micro_step_count: int = 0
    total_weight: float = 0.0
    grad_resp: float = 0.0
    grad_sal: float = 0.0
    grad_cur: float = 0.0


@dataclass(frozen=True)
class StepUpdateOutcome:
    """Result of applying a clipped tidal gradient step to the respiration model."""

    previous_state: RespirationModelState
    updated_state: RespirationModelState
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    skipped_empty: bool
    stale_momentum_reset: bool
    prediction_error: float
    loss_log_bounded: float
