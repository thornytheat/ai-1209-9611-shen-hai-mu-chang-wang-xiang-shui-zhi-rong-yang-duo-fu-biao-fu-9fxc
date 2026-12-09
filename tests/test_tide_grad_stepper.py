"""Unit tests for respiration-rate gradient stepping and stale state isolation."""

from __future__ import annotations

import math
import unittest

from mariculture_do_mask.aquaculture_wal import CalibrationRuleSet
from mariculture_do_mask.oxygen_cage_fold.contracts import CageFluxFold, OxygenFoldResult
from mariculture_do_mask.tide_grad_stepper import (
    StaleCalibrationStateError,
    TideGradStepperService,
)


def _make_fold(
    rule: CalibrationRuleSet,
    do_mean: float = 6.5,
    sal_delta: float = 0.4,
    cur_delta: float = 0.1,
    flux: float = 6.2,
    empty: bool = False,
) -> OxygenFoldResult:
    return OxygenFoldResult(
        rule_version=rule.version,
        rule_digest=rule.rule_digest,
        fence_epoch=rule.fence_epoch,
        active_count=0 if empty else 4,
        masked_count=0,
        total_weight=0.0 if empty else 4.0,
        global_do_mean=0.0 if empty else do_mean,
        global_do_variance=0.0 if empty else 0.04,
        global_salinity_delta=0.0 if empty else sal_delta,
        global_current_delta=0.0 if empty else cur_delta,
        global_oxygen_flux=0.0 if empty else flux,
        empty_degraded=empty,
        fold_digest="test-fold",
        cage_folds=(
            CageFluxFold("CAGE-01", 0 if empty else 4, 0, 0.0 if empty else 4.0, do_mean, 0.04, sal_delta, cur_delta, flux),
        ),
    )


class TestTideGradStepper(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = TideGradStepperService()
        self.rule_v1 = CalibrationRuleSet(version=1, rule_digest="dig-v1", fence_epoch=1)
        self.rule_v2 = CalibrationRuleSet(version=2, rule_digest="dig-v2", fence_epoch=2, learning_rate=0.12)

    def test_gradient_clipping_bounds_step_norm(self) -> None:
        state = self.svc.initial_state(self.rule_v1)
        huge_fold = _make_fold(self.rule_v1, sal_delta=20.0, cur_delta=10.0, flux=100.0)
        outcome = self.svc.step_from_fold(state, huge_fold, self.rule_v1, target_do_flux=0.0)
        self.assertTrue(outcome.was_clipped)
        self.assertAlmostEqual(outcome.clipped_grad_norm, self.rule_v1.max_grad_norm, places=9)
        self.assertGreater(outcome.raw_grad_norm, self.rule_v1.max_grad_norm)

    def test_extreme_scale_overflow_and_underflow_safety(self) -> None:
        state = self.svc.initial_state(self.rule_v1)
        huge_fold = _make_fold(self.rule_v1, sal_delta=1e155, cur_delta=1e155, flux=1e155)
        out_hi = self.svc.step_from_fold(state, huge_fold, self.rule_v1, target_do_flux=-1e155)
        self.assertTrue(math.isfinite(out_hi.raw_grad_norm))
        self.assertTrue(math.isfinite(out_hi.loss_log_bounded))
        self.assertTrue(math.isfinite(out_hi.updated_state.respiration_rate))

        tiny_fold = _make_fold(self.rule_v1, sal_delta=1e-220, cur_delta=1e-220, flux=1e-220)
        out_lo = self.svc.step_from_fold(state, tiny_fold, self.rule_v1, target_do_flux=0.0)
        self.assertTrue(math.isfinite(out_lo.updated_state.respiration_rate))
        self.assertTrue(math.isfinite(out_lo.loss_log_bounded))

    def test_empty_degraded_fold_skips_update_without_nan(self) -> None:
        state = self.svc.initial_state(self.rule_v1)
        empty_fold = _make_fold(self.rule_v1, empty=True)
        outcome = self.svc.step_from_fold(state, empty_fold, self.rule_v1)
        self.assertTrue(outcome.skipped_empty)
        self.assertEqual(outcome.updated_state, state)

    def test_stale_momentum_rejected_across_version_change(self) -> None:
        state_v1 = self.svc.initial_state(self.rule_v1)
        fold_v1 = _make_fold(self.rule_v1)
        stepped_v1 = self.svc.step_from_fold(state_v1, fold_v1, self.rule_v1, target_do_flux=3.0).updated_state
        self.assertNotEqual(stepped_v1.mom_resp, 0.0)

        fold_v2 = _make_fold(self.rule_v2)
        with self.assertRaises(StaleCalibrationStateError):
            self.svc.step_from_fold(stepped_v1, fold_v2, self.rule_v2, auto_reset_stale=False)

    def test_auto_reset_isolates_pre_rollback_momentum(self) -> None:
        state_v1 = self.svc.initial_state(self.rule_v1)
        stepped_v1 = self.svc.step_from_fold(state_v1, _make_fold(self.rule_v1), self.rule_v1, target_do_flux=1.0).updated_state
        rolled_rule = CalibrationRuleSet(version=1, rule_digest="dig-v1", fence_epoch=3)
        fold_rolled = _make_fold(rolled_rule)
        outcome = self.svc.step_from_fold(stepped_v1, fold_rolled, rolled_rule, target_do_flux=1.0, auto_reset_stale=True)
        self.assertTrue(outcome.stale_momentum_reset)
        self.assertEqual(outcome.updated_state.fence_epoch, 3)

    def test_gradient_accumulator_enforces_epoch_alignment(self) -> None:
        state_v1 = self.svc.initial_state(self.rule_v1)
        accum = self.svc.empty_accumulator(self.rule_v1)
        accum = self.svc.accumulate_fold(accum, state_v1, _make_fold(self.rule_v1), self.rule_v1)
        self.assertEqual(accum.micro_step_count, 1)
        with self.assertRaises(StaleCalibrationStateError):
            self.svc.accumulate_fold(accum, state_v1, _make_fold(self.rule_v1), self.rule_v2)
