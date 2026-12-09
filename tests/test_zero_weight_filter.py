"""Unit tests for zero-weight buoy filtering and offset-safe scaling."""

from __future__ import annotations

import math
import unittest

from mariculture_do_mask.aquaculture_wal import CalibrationRuleSet
from mariculture_do_mask.buoy_probe_intake import NormalizedBuoySample
from mariculture_do_mask.zero_weight_filter import (
    ZeroWeightFilterError,
    ZeroWeightFilterService,
)


def _make_sample(
    buoy_id: str,
    do_val: float,
    sal: float = 33.5,
    cur: float = 0.45,
    weight: float = 1.0,
    active: bool = True,
    cage_id: str = "CAGE-01",
    seq: int = 1,
    reason: str = "",
) -> NormalizedBuoySample:
    return NormalizedBuoySample(
        cage_id=cage_id,
        buoy_id=buoy_id,
        observed_utc=1_760_000_000 + seq,
        tidal_epoch=488_888,
        seq_no=seq,
        dissolved_oxygen=do_val,
        salinity=sal,
        current_speed=cur,
        weight=weight,
        slot_active=active,
        exclusion_reason=reason,
    )


class TestZeroWeightFilter(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = ZeroWeightFilterService()
        self.rule = CalibrationRuleSet(version=1, rule_digest="rule-v1", fence_epoch=1)

    def test_zero_weight_and_padding_strictly_zero_contribution(self) -> None:
        clean = [
            _make_sample("B1", 6.0, 33.0, 0.4, weight=1.0, seq=1),
            _make_sample("B2", 8.0, 34.0, 0.5, weight=3.0, seq=2),
        ]
        with_masked = clean + [
            _make_sample("PAD-1", 1e9, 1e9, 1e9, weight=0.0, active=False, seq=3, reason="unmoored_padding"),
            _make_sample("DRIFT", 5e8, -5e8, 999.0, weight=0.0, active=True, seq=4, reason="non_positive_weight"),
            _make_sample("FOUL", 25.0, 45.0, 3.0, weight=5.0, active=False, seq=5, reason="biofouled_sensor"),
        ]
        s_clean = self.svc.filter_and_scale(clean, self.rule)
        s_masked = self.svc.filter_and_scale(with_masked, self.rule)
        self.assertEqual(s_clean.active_count, s_masked.active_count)
        self.assertEqual(s_clean.total_weight, s_masked.total_weight)
        self.assertAlmostEqual(s_clean.do_stats.mean, s_masked.do_stats.mean, places=12)
        self.assertAlmostEqual(s_clean.do_stats.variance, s_masked.do_stats.variance, places=12)
        self.assertEqual(s_masked.masked_count, 3)

    def test_large_offset_cancellation_stability(self) -> None:
        base = 1_000_000.0
        samples = [
            _make_sample("B1", base + 1e-4, seq=1),
            _make_sample("B2", base + 3e-4, seq=2),
            _make_sample("B3", base + 5e-4, seq=3),
        ]
        summary = self.svc.filter_and_scale(samples, self.rule)
        self.assertTrue(math.isfinite(summary.do_stats.variance))
        self.assertGreater(summary.do_stats.variance, 0.0)
        self.assertAlmostEqual(summary.do_stats.mean, base + 3e-4, places=9)
        expected_var = ((2e-4) ** 2 + 0.0 + (2e-4) ** 2) / 3.0
        self.assertAlmostEqual(summary.do_stats.variance, expected_var, places=12)

    def test_constant_reading_zero_variance_guard(self) -> None:
        samples = [
            _make_sample("B1", 6.5, seq=1),
            _make_sample("B2", 6.5, seq=2),
            _make_sample("B3", 6.5, seq=3),
        ]
        summary = self.svc.filter_and_scale(samples, self.rule)
        self.assertTrue(summary.do_stats.constant_channel)
        self.assertGreater(summary.do_stats.std_safe, 0.0)
        for vec in summary.vectors:
            self.assertEqual(vec.do_zscore, 0.0)
            self.assertTrue(math.isfinite(vec.do_zscore))

    def test_all_masked_empty_batch_produces_no_nan(self) -> None:
        samples = [
            _make_sample("B1", 6.5, weight=0.0, active=False, seq=1),
            _make_sample("B2", 7.5, weight=-1.0, active=True, seq=2),
        ]
        summary = self.svc.filter_and_scale(samples, self.rule)
        self.assertTrue(summary.empty_degraded)
        self.assertEqual(summary.active_count, 0)
        self.assertEqual(summary.do_stats.mean, 0.0)
        self.assertEqual(summary.do_stats.variance, 0.0)

    def test_summarize_cages_excludes_zero_mask(self) -> None:
        samples = [
            _make_sample("B1", 6.0, cage_id="CAGE-01", weight=2.0, seq=1),
            _make_sample("B2", 99.0, cage_id="CAGE-01", weight=0.0, active=False, seq=2),
            _make_sample("B3", 7.0, cage_id="CAGE-02", weight=1.0, seq=3),
        ]
        summary = self.svc.filter_and_scale(samples, self.rule)
        cages = self.svc.summarize_cages(summary)
        self.assertEqual(cages["CAGE-01"]["weighted_do"], 6.0)
        self.assertEqual(cages["CAGE-01"]["active_buoys"], 1.0)
        self.assertEqual(cages["CAGE-02"]["weighted_do"], 7.0)

    def test_invalid_variance_eps_raises(self) -> None:
        bad_rule = CalibrationRuleSet(version=1, rule_digest="x", variance_eps=0.0)
        with self.assertRaises(ZeroWeightFilterError):
            self.svc.filter_and_scale([], bad_rule)
