"""Unit tests for deterministic cross-cage oxygen-flux folding."""

from __future__ import annotations

import random
import unittest

from mariculture_do_mask.aquaculture_wal import CalibrationRuleSet
from mariculture_do_mask.buoy_probe_intake import BuoyProbeIntakeService, BuoyReadingInput, TidalSliceConfig
from mariculture_do_mask.oxygen_cage_fold import OxygenCageFoldService, OxygenFoldError
from mariculture_do_mask.zero_weight_filter import ZeroWeightFilterService


class TestOxygenCageFold(unittest.TestCase):
    def setUp(self) -> None:
        self.intake = BuoyProbeIntakeService()
        self.flt = ZeroWeightFilterService()
        self.fold = OxygenCageFoldService()
        self.rule = CalibrationRuleSet(version=1, rule_digest="fold-v1", fence_epoch=1)
        self.cfg = TidalSliceConfig(window_seconds=3600, window_end_utc=2_000_000_000)

    def _sample_readings(self) -> list[BuoyReadingInput]:
        return [
            BuoyReadingInput("CAGE-01", "B1", "2025-10-09T02:00:00Z", 1, 6.234567, 33.1, 0.41, 1.2),
            BuoyReadingInput("CAGE-01", "B2", "2025-10-09T02:01:00Z", 2, 6.891234, 33.9, 0.52, 0.8),
            BuoyReadingInput("CAGE-02", "B1", "2025-10-09T02:02:00Z", 3, 5.912345, 32.8, 0.33, 1.5),
            BuoyReadingInput("CAGE-02", "PAD", "2025-10-09T02:02:00Z", 4, 1000.0, 99.0, 9.0, 0.0, moored=False),
            BuoyReadingInput("CAGE-03", "B1", "2025-10-09T02:03:00Z", 5, 7.123456, 34.2, 0.61, 2.1),
            BuoyReadingInput("CAGE-03", "B2", "2025-10-09T02:04:00Z", 6, 6.456789, 33.4, 0.48, 0.7),
        ]

    def test_shuffle_invariance_produces_identical_digest(self) -> None:
        readings = self._sample_readings()
        shuffled = list(readings)
        random.Random(17).shuffle(shuffled)

        f1 = self.fold.fold_summary(self.flt.filter_and_scale(self.intake.ingest_batch(readings, self.cfg).all_samples, self.rule))
        f2 = self.fold.fold_summary(self.flt.filter_and_scale(self.intake.ingest_batch(shuffled, self.cfg).all_samples, self.rule))
        self.assertEqual(f1.fold_digest, f2.fold_digest)
        self.assertEqual(f1.global_oxygen_flux, f2.global_oxygen_flux)
        self.assertEqual(f1.global_do_mean, f2.global_do_mean)

    def test_micro_batch_and_shard_merge_equivalence(self) -> None:
        readings = self._sample_readings()
        full = self.fold.fold_summary(
            self.flt.filter_and_scale(self.intake.ingest_batch(readings, self.cfg).all_samples, self.rule)
        )
        shard_folds = []
        for idx in range(0, len(readings), 2):
            chunk = readings[idx : idx + 2]
            norm = self.intake.ingest_batch(chunk, self.cfg)
            shard_folds.append(self.fold.fold_summary(self.flt.filter_and_scale(norm.all_samples, self.rule)))
        merged = self.fold.merge_folds(list(reversed(shard_folds)))
        self.assertEqual(full.fold_digest, merged.fold_digest)
        self.assertEqual(full.active_count, merged.active_count)
        self.assertEqual(full.masked_count, merged.masked_count)
        self.assertAlmostEqual(full.global_do_variance, merged.global_do_variance, places=14)

    def test_payload_roundtrip_preserves_fold_digest(self) -> None:
        readings = self._sample_readings()
        orig = self.fold.fold_summary(
            self.flt.filter_and_scale(self.intake.ingest_batch(readings, self.cfg).all_samples, self.rule)
        )
        restored = self.fold.fold_from_payload(orig.to_payload())
        self.assertEqual(orig.fold_digest, restored.fold_digest)
        self.assertEqual(orig.global_oxygen_flux, restored.global_oxygen_flux)

    def test_merge_rejects_mismatched_calibration_epochs(self) -> None:
        readings = self._sample_readings()
        r_v1 = CalibrationRuleSet(version=1, rule_digest="v1", fence_epoch=1)
        r_v2 = CalibrationRuleSet(version=2, rule_digest="v2", fence_epoch=2)
        f1 = self.fold.fold_summary(self.flt.filter_and_scale(self.intake.ingest_batch(readings[:2], self.cfg).all_samples, r_v1))
        f2 = self.fold.fold_summary(self.flt.filter_and_scale(self.intake.ingest_batch(readings[2:], self.cfg).all_samples, r_v2))
        with self.assertRaises(OxygenFoldError):
            self.fold.merge_folds([f1, f2])

    def test_empty_merge_requires_metadata_and_returns_degraded(self) -> None:
        with self.assertRaises(OxygenFoldError):
            self.fold.merge_folds([])
        empty = self.fold.merge_folds([], expected_version=1, expected_digest="v1", expected_epoch=1)
        self.assertTrue(empty.empty_degraded)
        self.assertEqual(empty.active_count, 0)

    def test_masked_slots_excluded_from_cage_flux(self) -> None:
        readings = [
            BuoyReadingInput("CAGE-09", "B1", "2025-10-09T02:00:00Z", 1, 6.0, 33.5, 0.45, 2.0),
            BuoyReadingInput("CAGE-09", "PAD", "2025-10-09T02:00:00Z", 2, 5000.0, 99.0, 9.0, 0.0, is_padding=True),
        ]
        folded = self.fold.fold_summary(
            self.flt.filter_and_scale(self.intake.ingest_batch(readings, self.cfg).all_samples, self.rule)
        )
        self.assertEqual(folded.active_count, 1)
        self.assertEqual(folded.masked_count, 1)
        self.assertAlmostEqual(folded.global_do_mean, 6.0, places=12)
