"""Overflow-safe respiration gradient accumulation and tidal decay stepping."""

from __future__ import annotations

import math
from typing import Sequence

from mariculture_do_mask.aquaculture_wal.contracts import CalibrationRuleSet
from mariculture_do_mask.oxygen_cage_fold.contracts import OxygenFoldResult
from mariculture_do_mask.zero_weight_filter.contracts import FilteredBatchSummary

from .contracts import (
    GradientAccumState,
    RespirationModelState,
    StaleCalibrationStateError,
    StepUpdateOutcome,
)


def _safe_hypot3(a: float, b: float, c: float) -> float:
    """Compute Euclidean norm without intermediate squaring overflow."""
    vals = [abs(a), abs(b), abs(c)]
    peak = max(vals)
    if peak == 0.0:
        return 0.0
    if not math.isfinite(peak):
        return float("inf")
    s0, s1, s2 = a / peak, b / peak, c / peak
    return peak * math.sqrt(s0 * s0 + s1 * s1 + s2 * s2)


def _safe_log_loss(residual: float) -> float:
    abs_r = abs(residual)
    if abs_r == 0.0:
        return 0.0
    if abs_r > 1e100:
        return 2.0 * math.log(abs_r) - math.log(2.0)
    return math.log1p(0.5 * abs_r * abs_r)


class TideGradStepperService:
    """Accumulates respiration gradients and updates parameters under version fences."""

    def initial_state(self, rule: CalibrationRuleSet) -> RespirationModelState:
        """Create a clean respiration model state bound to the given rule."""
        return RespirationModelState(
            respiration_rate=0.65,
            salinity_coef=0.12,
            current_coef=0.28,
            mom_resp=0.0,
            mom_sal=0.0,
            mom_cur=0.0,
            step_count=0,
            rule_version=rule.version,
            rule_digest=rule.rule_digest,
            fence_epoch=rule.fence_epoch,
        )

    def reset_for_rule(
        self,
        state: RespirationModelState,
        rule: CalibrationRuleSet,
    ) -> RespirationModelState:
        """Isolate stale tidal momentum and rebind weights to the active rule epoch."""
        return RespirationModelState(
            respiration_rate=state.respiration_rate,
            salinity_coef=state.salinity_coef,
            current_coef=state.current_coef,
            mom_resp=0.0,
            mom_sal=0.0,
            mom_cur=0.0,
            step_count=state.step_count,
            rule_version=rule.version,
            rule_digest=rule.rule_digest,
            fence_epoch=rule.fence_epoch,
        )

    def verify_alignment(self, state: RespirationModelState, rule: CalibrationRuleSet) -> None:
        """Ensure model state matches active calibration version, digest, and epoch."""
        if (
            state.rule_version != rule.version
            or state.rule_digest != rule.rule_digest
            or state.fence_epoch != rule.fence_epoch
        ):
            raise StaleCalibrationStateError(
                f"model state bound to (v{state.rule_version}, ep={state.fence_epoch}, {state.rule_digest}) "
                f"conflicts with active rule (v{rule.version}, ep={rule.fence_epoch}, {rule.rule_digest})"
            )

    def empty_accumulator(self, rule: CalibrationRuleSet) -> GradientAccumState:
        """Initialize an empty gradient accumulator bound to the given rule."""
        return GradientAccumState(
            rule_version=rule.version,
            rule_digest=rule.rule_digest,
            fence_epoch=rule.fence_epoch,
        )

    def compute_fold_gradients(
        self,
        state: RespirationModelState,
        fold: OxygenFoldResult,
        target_do_flux: float | None = None,
    ) -> tuple[float, float, float, float]:
        """Compute bounded gradients (g_resp, g_sal, g_cur, residual) from a fold."""
        if fold.empty_degraded or fold.total_weight <= 0.0 or fold.active_count <= 0:
            return 0.0, 0.0, 0.0, 0.0

        sal_f = fold.global_salinity_delta
        cur_f = fold.global_current_delta
        target = fold.global_oxygen_flux if target_do_flux is None else float(target_do_flux)
        predicted = (
            state.respiration_rate
            + state.salinity_coef * sal_f
            + state.current_coef * cur_f
        )
        residual = predicted - target
        if not math.isfinite(residual):
            residual = math.copysign(1e150, predicted if math.isfinite(predicted) else 1.0)

        scale_peak = max(1.0, abs(residual), abs(sal_f), abs(cur_f))
        if scale_peak > 1e140:
            r_scaled = residual / scale_peak
            g_resp = r_scaled
            g_sal = r_scaled * (sal_f / scale_peak)
            g_cur = r_scaled * (cur_f / scale_peak)
        else:
            g_resp = residual
            g_sal = residual * sal_f
            g_cur = residual * cur_f

        return float(g_resp), float(g_sal), float(g_cur), float(residual)

    def accumulate_fold(
        self,
        accum: GradientAccumState,
        state: RespirationModelState,
        fold: OxygenFoldResult,
        rule: CalibrationRuleSet,
    ) -> GradientAccumState:
        """Accumulate one fold's weighted gradient under strict calibration version fencing."""
        self.verify_alignment(state, rule)
        if (
            accum.rule_version != rule.version
            or accum.rule_digest != rule.rule_digest
            or accum.fence_epoch != rule.fence_epoch
        ):
            raise StaleCalibrationStateError("gradient accumulator belongs to an older calibration epoch")
        if (
            fold.rule_version != rule.version
            or fold.rule_digest != rule.rule_digest
            or fold.fence_epoch != rule.fence_epoch
        ):
            raise StaleCalibrationStateError("fold belongs to an older calibration epoch")

        if fold.empty_degraded or fold.total_weight <= 0.0:
            return accum

        g_resp, g_sal, g_cur, _ = self.compute_fold_gradients(state, fold)
        w = fold.total_weight
        new_w = accum.total_weight + w
        return GradientAccumState(
            rule_version=accum.rule_version,
            rule_digest=accum.rule_digest,
            fence_epoch=accum.fence_epoch,
            micro_step_count=accum.micro_step_count + 1,
            total_weight=new_w,
            grad_resp=accum.grad_resp + w * g_resp,
            grad_sal=accum.grad_sal + w * g_sal,
            grad_cur=accum.grad_cur + w * g_cur,
        )

    def step_from_fold(
        self,
        state: RespirationModelState,
        fold: OxygenFoldResult,
        rule: CalibrationRuleSet,
        target_do_flux: float | None = None,
        auto_reset_stale: bool = False,
        anomaly_attenuation: float = 1.0,
    ) -> StepUpdateOutcome:
        """Execute a clipped tidal-decay gradient step from an OxygenFoldResult."""
        stale_reset = False
        working_state = state
        if (
            state.rule_version != rule.version
            or state.rule_digest != rule.rule_digest
            or state.fence_epoch != rule.fence_epoch
        ):
            if not auto_reset_stale:
                self.verify_alignment(state, rule)
            working_state = self.reset_for_rule(state, rule)
            stale_reset = True

        if (
            fold.rule_version != rule.version
            or fold.rule_digest != rule.rule_digest
            or fold.fence_epoch != rule.fence_epoch
        ):
            raise StaleCalibrationStateError("cannot step using a fold produced under a stale rule")

        if fold.empty_degraded or fold.total_weight <= 0.0 or fold.active_count <= 0:
            return StepUpdateOutcome(
                previous_state=state,
                updated_state=working_state,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                skipped_empty=True,
                stale_momentum_reset=stale_reset,
                prediction_error=0.0,
                loss_log_bounded=0.0,
            )

        atten = max(0.0, min(1.0, float(anomaly_attenuation)))
        g_resp, g_sal, g_cur, residual = self.compute_fold_gradients(
            working_state,
            fold,
            target_do_flux=target_do_flux,
        )
        g_resp *= atten
        g_sal *= atten
        g_cur *= atten

        raw_norm = _safe_hypot3(g_resp, g_sal, g_cur)
        max_norm = max(1e-9, float(rule.max_grad_norm))
        was_clipped = raw_norm > max_norm
        if was_clipped and raw_norm > 0.0:
            scale = max_norm / raw_norm
            g_resp *= scale
            g_sal *= scale
            g_cur *= scale
            clipped_norm = max_norm
        else:
            clipped_norm = raw_norm

        decay = max(0.0, min(1.0, float(rule.tidal_decay)))
        lr = max(0.0, float(rule.learning_rate))
        mom_resp = decay * working_state.mom_resp + g_resp
        mom_sal = decay * working_state.mom_sal + g_sal
        mom_cur = decay * working_state.mom_cur + g_cur

        next_state = RespirationModelState(
            respiration_rate=working_state.respiration_rate - lr * mom_resp,
            salinity_coef=working_state.salinity_coef - lr * mom_sal,
            current_coef=working_state.current_coef - lr * mom_cur,
            mom_resp=mom_resp,
            mom_sal=mom_sal,
            mom_cur=mom_cur,
            step_count=working_state.step_count + 1,
            rule_version=rule.version,
            rule_digest=rule.rule_digest,
            fence_epoch=rule.fence_epoch,
        )
        return StepUpdateOutcome(
            previous_state=state,
            updated_state=next_state,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            skipped_empty=False,
            stale_momentum_reset=stale_reset,
            prediction_error=residual,
            loss_log_bounded=_safe_log_loss(residual),
        )

    def summarize_filtered_stability(self, summaries: Sequence[FilteredBatchSummary]) -> dict[str, float]:
        """Compute diagnostic active/masked ratio across filtered summaries."""
        active = sum(s.active_count for s in summaries)
        masked = sum(s.masked_count for s in summaries)
        total = active + masked
        return {
            "active_slots": float(active),
            "masked_slots": float(masked),
            "active_ratio": float(active / total) if total > 0 else 0.0,
        }
