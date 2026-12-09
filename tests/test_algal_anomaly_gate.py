"""Unit tests for algal-bloom anomaly gating and calibration fence isolation."""

from __future__ import annotations

import math
import unittest

from mariculture_do_mask.algal_anomaly_gate import (
    AlgalAnomalyGateService,
    AlgalFenceError,
    bounded_sigmoid,
    shifted_softmax_probs,
)
from mariculture_do_mask.aquaculture_wal import CalibrationRuleSet
from mariculture_do_mask.oxygen_cage_fold.contracts import CageFluxFold, OxygenFoldResult
from mariculture_do_mask.tide_grad_stepper import TideGradStepperService


def _fold_two_cages(rule: CalibrationRuleSet, flux_b: float = 6.2) -> OxygenFoldResult:
    c1 = CageFluxFold("CAGE-01", 3, 0, 3.0, 6.5, 0.02, 0.1, 0.05, 0.7)
    c2 = CageFluxFold("CAGE-02", 1, 0, 1.0, 26.0 if flux_b > 20 else 6.6, 0.03, 2.0, 0.9, flux_b)
    return OxygenFoldResult(
        rule_version=rule.version,
        rule_digest=rule.rule_digest,
        fence_epoch=rule.fence_epoch,
        active_count=4,
        masked_count=0,
        total_weight=4.0,
        global_do_mean=7.0,
        global_do_variance=0.04,
        global_salinity_delta=0.5,
        global_current_delta=0.2,
        global_oxygen_flux=(0.7 * 3 + flux_b) / 4.0,
        empty_degraded=False,
        fold_digest="two-cages",
        cage_folds=(c1, c2),
    )


class TestAlgalAnomalyGate(unittest.TestCase):
    def setUp(self) -> None:
        self.gate = AlgalAnomalyGateService()
        self.stepper = TideGradStepperService()
        self.rule_v1 = CalibrationRuleSet(version=1, rule_digest="gate-v1", fence_epoch=1)
        self.rule_v2 = CalibrationRuleSet(version=2, rule_digest="gate-v2", fence_epoch=2)

    def test_extreme_logits_shifted_softmax_and_sigmoid_no_overflow(self) -> None:
        probs, lp = shifted_softmax_probs([650.0, 649.0, -650.0])
        self.assertEqual(len(probs), 3)
        self.assertTrue(all(math.isfinite(p) for p in probs))
        self.assertAlmostEqual(sum(probs), 1.0, places=12)
        self.assertTrue(math.isfinite(lp))
        self.assertAlmostEqual(bounded_sigmoid(750.0), 1.0, places=12)
        self.assertGreaterEqual(bounded_sigmoid(-750.0), 0.0)

    def test_bloom_spike_attenuates_without_full_drop(self) -> None:
        state = self.stepper.initial_state(self.rule_v1)
        fence = self.gate.initial_fence(self.rule_v1)
        fold = _fold_two_cages(self.rule_v1, flux_b=25.0)
        decision = self.gate.evaluate_fold(fold, state, fence, self.rule_v1)
        self.assertGreaterEqual(decision.anomalous_cage_count, 1)
        self.assertGreater(decision.effective_attenuation, 0.0)
        self.assertLess(decision.effective_attenuation, 1.0)
        anomalous = [a for a in decision.assessments if a.cage_id == "CAGE-02"][0]
        self.assertTrue(anomalous.flagged_anomalous)
        self.assertTrue(anomalous.retract_recommended)

    def test_extra_extreme_spike_logits_handled_cleanly(self) -> None:
        state = self.stepper.initial_state(self.rule_v1)
        fence = self.gate.initial_fence(self.rule_v1)
        fold = _fold_two_cages(self.rule_v1, flux_b=0.8)
        decision = self.gate.evaluate_fold(
            fold,
            state,
            fence,
            self.rule_v1,
            extra_spike_logits={"CAGE-01": -580.0, "CAGE-02": 580.0},
        )
        self.assertTrue(math.isfinite(decision.log_partition_score))
        self.assertEqual(decision.anomalous_cage_count, 1)

    def test_stale_fence_rejected_across_rule_change(self) -> None:
        state_v2 = self.stepper.initial_state(self.rule_v2)
        fence_v1 = self.gate.initial_fence(self.rule_v1)
        fold_v2 = _fold_two_cages(self.rule_v2, flux_b=0.8)
        with self.assertRaises(AlgalFenceError):
            self.gate.evaluate_fold(fold_v2, state_v2, fence_v1, self.rule_v2, auto_reset_stale=False)

    def test_auto_reset_clears_stale_ewma_baseline_on_rollback(self) -> None:
        state_v1 = self.stepper.initial_state(self.rule_v1)
        fence_v1 = self.gate.initial_fence(self.rule_v1)
        dec1 = self.gate.evaluate_fold(_fold_two_cages(self.rule_v1, flux_b=25.0), state_v1, fence_v1, self.rule_v1)
        self.assertGreater(dec1.updated_fence.evaluated_cages, 0)

        rolled = CalibrationRuleSet(version=1, rule_digest="gate-v1", fence_epoch=3)
        state_rolled = self.stepper.initial_state(rolled)
        dec2 = self.gate.evaluate_fold(
            _fold_two_cages(rolled, flux_b=0.8),
            state_rolled,
            dec1.updated_fence,
            rolled,
            auto_reset_stale=True,
        )
        self.assertTrue(dec2.fence_was_reset)
        self.assertEqual(dec2.updated_fence.evaluated_cages, 2)

    def test_empty_fold_returns_neutral_attenuation(self) -> None:
        state = self.stepper.initial_state(self.rule_v1)
        fence = self.gate.initial_fence(self.rule_v1)
        empty = OxygenFoldResult(
            rule_version=1,
            rule_digest="gate-v1",
            fence_epoch=1,
            active_count=0,
            masked_count=2,
            total_weight=0.0,
            global_do_mean=0.0,
            global_do_variance=0.0,
            global_salinity_delta=0.0,
            global_current_delta=0.0,
            global_oxygen_flux=0.0,
            empty_degraded=True,
            fold_digest="empty",
        )
        dec = self.gate.evaluate_fold(empty, state, fence, self.rule_v1)
        self.assertEqual(dec.effective_attenuation, 1.0)
        self.assertEqual(dec.anomalous_cage_count, 0)
