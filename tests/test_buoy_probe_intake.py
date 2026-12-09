"""Unit tests for offshore buoy probe intake and tidal window slicing."""

from __future__ import annotations

import unittest

from mariculture_do_mask.buoy_probe_intake import (
    BuoyProbeIntakeService,
    BuoyReadingInput,
    IntakeValidationError,
    TidalSliceConfig,
    parse_utc_timestamp,
)


class TestBuoyProbeIntake(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = BuoyProbeIntakeService()
        self.window_end, _ = parse_utc_timestamp("2025-10-09T02:30:00Z")
        self.cfg = TidalSliceConfig(window_seconds=3600, window_end_utc=self.window_end)

    def test_timezone_offset_utc_equivalence(self) -> None:
        utc_z, _ = parse_utc_timestamp("2025-10-09T02:15:00Z")
        utc_plus8, _ = parse_utc_timestamp("2025-10-09T10:15:00+08:00")
        utc_minus5, _ = parse_utc_timestamp("2025-10-08T21:15:00-05:00")
        self.assertEqual(utc_z, utc_plus8)
        self.assertEqual(utc_z, utc_minus5)

        r1 = BuoyReadingInput("CAGE-01", "B1", "2025-10-09T02:15:00Z", 1, 6.4, 33.4, 0.4)
        r2 = BuoyReadingInput("CAGE-01", "B2", "2025-10-09T10:15:00+08:00", 2, 6.5, 33.5, 0.5)
        s1, _ = self.svc.normalize_reading(r1, self.cfg)
        s2, _ = self.svc.normalize_reading(r2, self.cfg)
        self.assertEqual(s1.observed_utc, s2.observed_utc)
        self.assertEqual(s1.tidal_epoch, s2.tidal_epoch)

    def test_future_tidal_window_cutoff_rejects_leakage(self) -> None:
        on_boundary = BuoyReadingInput("CAGE-01", "B1", "2025-10-09T02:30:00Z", 1, 6.8, 33.5, 0.4)
        future_plus8 = BuoyReadingInput("CAGE-01", "B2", "2025-10-09T10:30:01+08:00", 2, 9.9, 34.0, 0.8)
        batch = self.svc.ingest_batch([on_boundary, future_plus8], config=self.cfg)
        self.assertEqual(len(batch.accepted), 1)
        self.assertEqual(batch.future_rejected_count, 1)
        self.assertEqual(batch.excluded[0].exclusion_reason, "future_window_cutoff")
        self.assertFalse(batch.excluded[0].slot_active)

    def test_unmoored_padding_and_auto_slot_padding(self) -> None:
        active = BuoyReadingInput("CAGE-02", "B1", "2025-10-09T02:10:00Z", 1, 6.1, 33.2, 0.35, weight=1.5)
        unmoored = BuoyReadingInput(
            "CAGE-02", "B-DRIFT", "2025-10-09T02:10:00Z", 2, 9999.0, 9999.0, 9999.0, weight=2.0, moored=False
        )
        batch = self.svc.ingest_batch([active, unmoored], config=self.cfg, micro_batch_size=2, pad_to_slots=4)
        self.assertEqual(len(batch.accepted), 1)
        self.assertEqual(batch.padding_slot_count, 3)
        self.assertEqual(len(batch.micro_batches), 2)
        for sample in batch.excluded:
            self.assertEqual(sample.weight, 0.0)
            self.assertEqual(sample.dissolved_oxygen, 0.0)
            self.assertFalse(sample.slot_active)

    def test_biofouled_and_missing_sentinels_masked(self) -> None:
        fouled = BuoyReadingInput("CAGE-03", "B1", "2025-10-09T02:05:00Z", 1, 6.2, 33.1, 0.4, biofouled=True)
        sentinel = BuoyReadingInput("CAGE-03", "B2", "2025-10-09T02:06:00Z", 2, -999.0, 33.1, 0.4)
        nan_sal = BuoyReadingInput("CAGE-03", "B3", "2025-10-09T02:07:00Z", 3, 6.2, float("nan"), 0.4)
        batch = self.svc.ingest_batch([fouled, sentinel, nan_sal], config=self.cfg)
        self.assertEqual(len(batch.accepted), 0)
        self.assertEqual([s.exclusion_reason for s in batch.excluded], ["biofouled_sensor", "missing_sentinel", "missing_sentinel"])

    def test_partition_by_tidal_epoch_ignores_masked(self) -> None:
        r1 = BuoyReadingInput("CAGE-01", "B2", "2025-10-09T01:55:00Z", 2, 6.0, 33.0, 0.3)
        r2 = BuoyReadingInput("CAGE-01", "B1", "2025-10-09T02:05:00Z", 1, 6.4, 33.1, 0.4)
        r_zero = BuoyReadingInput("CAGE-01", "B3", "2025-10-09T02:05:00Z", 3, 7.0, 33.1, 0.4, weight=0.0)
        batch = self.svc.ingest_batch([r1, r2, r_zero], config=self.cfg)
        buckets = self.svc.partition_by_tidal_epoch(batch.all_samples)
        self.assertEqual(len(buckets), 2)
        self.assertEqual(sum(len(v) for v in buckets.values()), 2)

    def test_malformed_payload_raises_validation_error(self) -> None:
        with self.assertRaises(IntakeValidationError):
            self.svc.build_reading({"cage_id": "", "observed_at": "2025-10-09T02:00:00Z"})
        with self.assertRaises(IntakeValidationError):
            parse_utc_timestamp("not-a-timestamp")
