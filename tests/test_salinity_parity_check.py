"""Unit tests for five-topology numerical parity and O(N) memory probe."""

from __future__ import annotations

import unittest

from mariculture_do_mask.aquaculture_wal import CalibrationRuleSet
from mariculture_do_mask.buoy_probe_intake import BuoyReadingInput, parse_utc_timestamp
from mariculture_do_mask.salinity_parity_check import SalinityParityCheckService


class TestSalinityParityCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SalinityParityCheckService()
        self.rule = CalibrationRuleSet(version=1, rule_digest="parity-v1", fence_epoch=1)

    def test_five_topology_strict_numerical_parity(self) -> None:
        readings, end_utc = self.svc.generate_synthetic_readings(36, seed=2025)
        report = self.svc.verify_five_topology_parity(readings, self.rule, end_utc)
        self.assertTrue(report.all_digests_matched)
        self.assertTrue(report.all_matched)
        self.assertLessEqual(report.max_flux_diff, 1e-12)
        self.assertLessEqual(report.max_param_diff, 1e-12)
        self.assertEqual(len(report.snapshots), 5)

    def test_parity_with_mixed_timezones_and_unmoored_padding(self) -> None:
        end_utc, _ = parse_utc_timestamp("2025-10-09T03:00:00Z")
        readings = [
            BuoyReadingInput("CAGE-A", "B1", "2025-10-09T02:10:00Z", 1, 6.2, 33.1, 0.4, 1.3),
            BuoyReadingInput("CAGE-A", "B2", "2025-10-09T10:15:00+08:00", 2, 6.9, 33.8, 0.5, 0.7),
            BuoyReadingInput("CAGE-A", "PAD", "2025-10-09T02:15:00Z", 3, 1e6, 1e6, 1e6, 0.0, moored=False, is_padding=True),
            BuoyReadingInput("CAGE-B", "B3", "2025-10-09T02:20:00Z", 4, 5.8, 32.9, 0.3, 1.1),
            BuoyReadingInput("CAGE-B", "FUT", "2025-10-09T03:30:00Z", 5, 9.9, 35.0, 1.2, 1.0),
        ]
        report = self.svc.verify_five_topology_parity(readings, self.rule, end_utc)
        self.assertTrue(report.all_matched)
        for snap in report.snapshots:
            self.assertEqual(snap.active_count, 3)

    def test_linear_memory_bench_bounded_growth(self) -> None:
        bench = self.svc.run_linear_memory_bench(items=300, micro_batch_size=10)
        self.assertEqual(bench.items, 300)
        self.assertGreater(bench.throughput_items_per_sec, 0.0)
        self.assertGreater(bench.peak_memory_kib, 0.0)
        self.assertLess(bench.memory_growth_ratio, 3.5)

    def test_fault_replay_all_checks_pass(self) -> None:
        replay = self.svc.run_fault_replay()
        self.assertTrue(replay.passed)
        self.assertTrue(all(replay.checks.values()))

    def test_synthetic_generator_deterministic_seed(self) -> None:
        r1, e1 = self.svc.generate_synthetic_readings(20, seed=77)
        r2, e2 = self.svc.generate_synthetic_readings(20, seed=77)
        self.assertEqual(e1, e2)
        self.assertEqual(r1, r2)
