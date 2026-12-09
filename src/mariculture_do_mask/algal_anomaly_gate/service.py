"""Overflow-safe algal-bloom spike gating with calibration fence isolation."""

from __future__ import annotations

import math
from typing import Sequence

from mariculture_do_mask.aquaculture_wal.contracts import CalibrationRuleSet
from mariculture_do_mask.oxygen_cage_fold.contracts import OxygenFoldResult
from mariculture_do_mask.tide_grad_stepper.contracts import RespirationModelState

from .contracts import (
    AlgalFenceError,
    AlgalFenceState,
    AlgalGateDecision,
    CageBloomAssessment,
)


def bounded_sigmoid(logit: float) -> float:
    """Evaluate logistic probability without overflow or NaN on extreme logits."""
    if not math.isfinite(logit):
        return 1.0 if logit > 0.0 else 0.0
    if logit >= 0.0:
        clamped = min(logit, 700.0)
        return 1.0 / (1.0 + math.exp(-clamped))
    clamped = max(logit, -700.0)
    ex = math.exp(clamped)
    return ex / (1.0 + ex)


def shifted_softmax_probs(logits: Sequence[float]) -> tuple[tuple[float, ...], float]:
    """Evaluate normalized exponential weights and log-sum partition safely."""
    if not logits:
        return (), 0.0
    clean = [float(x) if math.isfinite(x) else (-700.0 if x < 0 else 700.0) for x in logits]
    peak = max(clean)
    shifted_exps = [math.exp(max(x - peak, -745.0)) for x in clean]
    denom = sum(shifted_exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(clean)
        return tuple(uniform for _ in clean), peak
    probs = tuple(val / denom for val in shifted_exps)
    log_partition = peak + math.log(denom)
    return probs, float(log_partition)


class AlgalAnomalyGateService:
    """Evaluates cross-cage algal-bloom risk and isolates stale calibration fences."""

    def initial_fence(self, rule: CalibrationRuleSet) -> AlgalFenceState:
        """Create an initial clean fence bound to the active calibration rule."""
        return AlgalFenceState(
            rule_version=rule.version,
            rule_digest=rule.rule_digest,
            fence_epoch=rule.fence_epoch,
        )

    def reset_fence(self, rule: CalibrationRuleSet) -> AlgalFenceState:
        """Discard stale bloom baselines and initialize a fresh fence for the rule."""
        return self.initial_fence(rule)

    def verify_fence(self, fence: AlgalFenceState, rule: CalibrationRuleSet) -> None:
        """Reject fences tied to superseded calibration versions or epochs."""
        if (
            fence.rule_version != rule.version
            or fence.rule_digest != rule.rule_digest
            or fence.fence_epoch != rule.fence_epoch
        ):
            raise AlgalFenceError(
                f"stale algal fence (v{fence.rule_version}, ep={fence.fence_epoch}) "
                f"does not match active rule (v{rule.version}, ep={rule.fence_epoch})"
            )

    def evaluate_fold(
        self,
        fold: OxygenFoldResult,
        model_state: RespirationModelState,
        fence: AlgalFenceState,
        rule: CalibrationRuleSet,
        auto_reset_stale: bool = False,
        extra_spike_logits: dict[str, float] | None = None,
    ) -> AlgalGateDecision:
        """Score per-cage algal-bloom anomalies and compute effective attenuation."""
        fence_reset = False
        active_fence = fence
        if (
            fence.rule_version != rule.version
            or fence.rule_digest != rule.rule_digest
            or fence.fence_epoch != rule.fence_epoch
        ):
            if not auto_reset_stale:
                self.verify_fence(fence, rule)
            active_fence = self.reset_fence(rule)
            fence_reset = True

        if (
            fold.rule_version != rule.version
            or fold.rule_digest != rule.rule_digest
            or fold.fence_epoch != rule.fence_epoch
        ):
            raise AlgalFenceError("fold calibration metadata mismatches active rule")

        if (
            model_state.rule_version != rule.version
            or model_state.rule_digest != rule.rule_digest
            or model_state.fence_epoch != rule.fence_epoch
        ):
            raise AlgalFenceError("model_state calibration metadata mismatches active rule")

        if fold.empty_degraded or not fold.cage_folds:
            return AlgalGateDecision(
                rule_version=rule.version,
                rule_digest=rule.rule_digest,
                fence_epoch=rule.fence_epoch,
                effective_attenuation=1.0,
                log_partition_score=0.0,
                anomalous_cage_count=0,
                fence_was_reset=fence_reset,
                updated_fence=active_fence,
                assessments=(),
            )

        overrides = extra_spike_logits or {}
        raw_logits: list[float] = []
        active_cages = [cf for cf in fold.cage_folds if cf.active_count > 0 and cf.total_weight > 0.0]

        if not active_cages:
            return AlgalGateDecision(
                rule_version=rule.version,
                rule_digest=rule.rule_digest,
                fence_epoch=rule.fence_epoch,
                effective_attenuation=1.0,
                log_partition_score=0.0,
                anomalous_cage_count=0,
                fence_was_reset=fence_reset,
                updated_fence=active_fence,
                assessments=(),
            )

        for cf in active_cages:
            expected_flux = (
                model_state.respiration_rate
                + model_state.salinity_coef * cf.weighted_salinity_delta
                + model_state.current_coef * cf.weighted_current_delta
            )
            flux_dev = abs(cf.weighted_oxygen_flux - expected_flux)
            sal_pressure = abs(cf.weighted_salinity_delta) * 0.25
            base_logit = 0.8 * flux_dev + sal_pressure - 1.5
            logit = overrides.get(cf.cage_id, base_logit)
            raw_logits.append(float(logit))

        softmax_shares, log_partition = shifted_softmax_probs(raw_logits)
        assessments: list[CageBloomAssessment] = []
        weighted_atten = 0.0
        total_share = 0.0
        anomalous_count = 0

        for cf, logit, share in zip(active_cages, raw_logits, softmax_shares):
            prob = bounded_sigmoid(logit)
            flagged = prob >= rule.bloom_gate_threshold
            if flagged:
                anomalous_count += 1
                atten = max(0.05, min(1.0, float(rule.bloom_attenuation)))
            else:
                atten = 1.0
            retract_rec = bool(
                prob >= 0.995 and (cf.weighted_do_mean > rule.do_ceiling_mg_l or cf.active_count == 1)
            )
            assessments.append(
                CageBloomAssessment(
                    cage_id=cf.cage_id,
                    raw_spike_logit=logit,
                    bloom_probability=prob,
                    softmax_share=share,
                    attenuation_factor=atten,
                    flagged_anomalous=flagged,
                    retract_recommended=retract_rec,
                )
            )
            weighted_atten += share * atten
            total_share += share

        eff_atten = weighted_atten / total_share if total_share > 0.0 else 1.0
        mean_prob = sum(a.bloom_probability for a in assessments) / len(assessments)
        new_fence = AlgalFenceState(
            rule_version=rule.version,
            rule_digest=rule.rule_digest,
            fence_epoch=rule.fence_epoch,
            baseline_flux=0.7 * active_fence.baseline_flux + 0.3 * fold.global_oxygen_flux,
            ewma_bloom_score=0.7 * active_fence.ewma_bloom_score + 0.3 * mean_prob,
            evaluated_cages=active_fence.evaluated_cages + len(assessments),
        )
        return AlgalGateDecision(
            rule_version=rule.version,
            rule_digest=rule.rule_digest,
            fence_epoch=rule.fence_epoch,
            effective_attenuation=float(eff_atten),
            log_partition_score=log_partition,
            anomalous_cage_count=anomalous_count,
            fence_was_reset=fence_reset,
            updated_fence=new_fence,
            assessments=tuple(assessments),
        )
