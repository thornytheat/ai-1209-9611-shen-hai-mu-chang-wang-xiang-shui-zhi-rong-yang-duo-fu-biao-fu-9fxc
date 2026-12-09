"""Multi-topology parity verification, linear memory bench, and fault replay."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from mariculture_do_mask.algal_anomaly_gate.service import (
    AlgalAnomalyGateService,
    bounded_sigmoid,
    shifted_softmax_probs,
)
from mariculture_do_mask.aquaculture_wal.contracts import (
    CalibrationRuleSet,
    OptimisticLockConflictError,
)
from mariculture_do_mask.aquaculture_wal.service import AquacultureWalStore
from mariculture_do_mask.buoy_probe_intake.contracts import (
    BuoyReadingInput,
    TidalSliceConfig,
)
from mariculture_do_mask.buoy_probe_intake.service import (
    BuoyProbeIntakeService,
    parse_utc_timestamp,
)
from mariculture_do_mask.oxygen_cage_fold.contracts import OxygenFoldResult
from mariculture_do_mask.oxygen_cage_fold.service import OxygenCageFoldService
from mariculture_do_mask.tide_grad_stepper.contracts import StaleCalibrationStateError
from mariculture_do_mask.tide_grad_stepper.service import TideGradStepperService
from mariculture_do_mask.zero_weight_filter.service import ZeroWeightFilterService

from .contracts import (
    FaultScenarioReport,
    LinearBenchReport,
    TopologyParityReport,
    TopologySnapshot,
)


class SalinityParityCheckService:
    """Verifies numerical equivalence across batching/sharding topologies and memory bounds."""

    def __init__(self) -> None:
        self._intake = BuoyProbeIntakeService()
        self._filter = ZeroWeightFilterService()
        self._fold = OxygenCageFoldService()
        self._stepper = TideGradStepperService()
        self._gate = AlgalAnomalyGateService()

    def _run_topology(
        self,
        name: str,
        readings: Sequence[BuoyReadingInput],
        rule: CalibrationRuleSet,
        config: TidalSliceConfig,
        micro_batch_size: int,
        shard_splits: int = 1,
    ) -> TopologySnapshot:
        if shard_splits > 1:
            shards: list[list[BuoyReadingInput]] = [[] for _ in range(shard_splits)]
            for idx, item in enumerate(readings):
                shards[idx % shard_splits].append(item)
            shard_folds: list[OxygenFoldResult] = []
            for shard in reversed(shards):
                if not shard:
                    continue
                batch = self._intake.ingest_batch(shard, config=config, micro_batch_size=micro_batch_size)
                sub_folds = [
                    self._fold.fold_summary(self._filter.filter_and_scale(mb, rule))
                    for mb in batch.micro_batches
                ]
                shard_folds.append(
                    self._fold.merge_folds(
                        sub_folds,
                        expected_version=rule.version,
                        expected_digest=rule.rule_digest,
                        expected_epoch=rule.fence_epoch,
                    )
                )
            merged_fold = self._fold.merge_folds(
                shard_folds,
                expected_version=rule.version,
                expected_digest=rule.rule_digest,
                expected_epoch=rule.fence_epoch,
            )
        else:
            batch = self._intake.ingest_batch(readings, config=config, micro_batch_size=micro_batch_size)
            sub_folds = [
                self._fold.fold_summary(self._filter.filter_and_scale(mb, rule))
                for mb in batch.micro_batches
            ]
            merged_fold = self._fold.merge_folds(
                sub_folds,
                expected_version=rule.version,
                expected_digest=rule.rule_digest,
                expected_epoch=rule.fence_epoch,
            )

        base_state = self._stepper.initial_state(rule)
        fence = self._gate.initial_fence(rule)
        decision = self._gate.evaluate_fold(merged_fold, base_state, fence, rule)
        step = self._stepper.step_from_fold(
            base_state,
            merged_fold,
            rule,
            target_do_flux=5.8,
            anomaly_attenuation=decision.effective_attenuation,
        )
        return TopologySnapshot(
            topology_name=name,
            active_count=merged_fold.active_count,
            total_weight=merged_fold.total_weight,
            global_do_mean=merged_fold.global_do_mean,
            global_do_variance=merged_fold.global_do_variance,
            global_oxygen_flux=merged_fold.global_oxygen_flux,
            fold_digest=merged_fold.fold_digest,
            respiration_rate=step.updated_state.respiration_rate,
            salinity_coef=step.updated_state.salinity_coef,
            current_coef=step.updated_state.current_coef,
        )

    def verify_five_topology_parity(
        self,
        readings: Sequence[BuoyReadingInput],
        rule: CalibrationRuleSet,
        window_end_utc: int,
        seed: int = 42,
    ) -> TopologyParityReport:
        """Compare single-item, micro-batch, full-batch, shuffled, and multi-shard modes."""
        cfg = TidalSliceConfig(window_seconds=3600, window_end_utc=window_end_utc)
        shuffled = list(readings)
        random.Random(seed).shuffle(shuffled)

        snaps = (
            self._run_topology("single_item_bs1", readings, rule, cfg, micro_batch_size=1),
            self._run_topology("micro_batch_bs3", readings, rule, cfg, micro_batch_size=3),
            self._run_topology("full_batch", readings, rule, cfg, micro_batch_size=max(1, len(readings))),
            self._run_topology("shuffled_bs4", shuffled, rule, cfg, micro_batch_size=4),
            self._run_topology("multi_shard_3", shuffled, rule, cfg, micro_batch_size=2, shard_splits=3),
        )
        ref = snaps[0]
        digests_ok = all(s.fold_digest == ref.fold_digest for s in snaps)
        max_flux = max(abs(s.global_oxygen_flux - ref.global_oxygen_flux) for s in snaps)
        max_param = max(
            max(
                abs(s.respiration_rate - ref.respiration_rate),
                abs(s.salinity_coef - ref.salinity_coef),
                abs(s.current_coef - ref.current_coef),
            )
            for s in snaps
        )
        matched = digests_ok and max_flux <= 1e-12 and max_param <= 1e-12
        return TopologyParityReport(
            all_matched=matched,
            all_digests_matched=digests_ok,
            max_flux_diff=max_flux,
            max_param_diff=max_param,
            snapshots=snaps,
        )

    def generate_synthetic_readings(self, count: int, seed: int = 9611) -> tuple[list[BuoyReadingInput], int]:
        """Generate deterministic offshore cage telemetry including masked buoy slots."""
        rng = random.Random(seed)
        base_ts = 1_760_000_000
        readings: list[BuoyReadingInput] = []
        for idx in range(count):
            cage_num = (idx % 6) + 1
            buoy_num = (idx % 4) + 1
            ts = base_ts + (idx % 30) * 60
            iso = f"2025-10-09T02:{(ts // 60) % 60:02d}:00Z" if idx % 2 == 0 else f"2025-10-09T10:{(ts // 60) % 60:02d}:00+08:00"
            moored = (idx % 11) != 0
            biofouled = (idx % 17) == 0
            weight = 0.0 if (not moored or biofouled) else round(0.5 + rng.random() * 1.5, 4)
            readings.append(
                BuoyReadingInput(
                    cage_id=f"CAGE-{cage_num:02d}",
                    buoy_id=f"BUOY-{cage_num:02d}-{buoy_num:02d}" if moored else "",
                    observed_at=iso,
                    seq_no=idx + 1,
                    dissolved_oxygen=round(6.2 + rng.uniform(-0.8, 0.9), 4),
                    salinity=round(33.5 + rng.uniform(-1.1, 1.1), 4),
                    current_speed=round(0.45 + rng.uniform(-0.2, 0.35), 4),
                    weight=weight,
                    moored=moored,
                    biofouled=biofouled,
                    is_padding=not moored,
                )
            )
        end_utc, _ = parse_utc_timestamp("2025-10-09T02:59:59Z")
        return readings, end_utc

    def _run_stream_fold(self, count: int, micro_batch_size: int) -> tuple[float, float, str]:
        readings, end_utc = self.generate_synthetic_readings(count)
        cfg = TidalSliceConfig(window_seconds=3600, window_end_utc=end_utc)
        rule = CalibrationRuleSet(version=1, rule_digest="bench-v1", fence_epoch=1)

        tracemalloc.start()
        t0 = time.perf_counter()
        folds: list[OxygenFoldResult] = []
        for idx in range(0, len(readings), micro_batch_size):
            chunk = readings[idx : idx + micro_batch_size]
            batch = self._intake.ingest_batch(chunk, config=cfg, micro_batch_size=micro_batch_size)
            for mb in batch.micro_batches:
                scaled = self._filter.filter_and_scale(mb, rule)
                folds.append(self._fold.fold_summary(scaled))
        merged = self._fold.merge_folds(
            folds,
            expected_version=rule.version,
            expected_digest=rule.rule_digest,
            expected_epoch=rule.fence_epoch,
        )
        elapsed = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return elapsed, peak_bytes / 1024.0, merged.fold_digest

    def run_linear_memory_bench(self, items: int = 1200, micro_batch_size: int = 8) -> LinearBenchReport:
        """Benchmark throughput and tracemalloc peak memory at N and N/2."""
        half_n = max(50, items // 2)
        _, half_peak_kib, _ = self._run_stream_fold(half_n, micro_batch_size)
        elapsed, full_peak_kib, digest = self._run_stream_fold(items, micro_batch_size)
        ratio = full_peak_kib / max(half_peak_kib, 1.0)
        return LinearBenchReport(
            items=items,
            micro_batch_size=micro_batch_size,
            elapsed_seconds=round(elapsed, 6),
            throughput_items_per_sec=round(items / max(elapsed, 1e-9), 2),
            peak_memory_kib=round(full_peak_kib, 2),
            half_scale_peak_kib=round(half_peak_kib, 2),
            memory_growth_ratio=round(ratio, 3),
            fold_digest=digest,
        )

    def run_fault_replay(self) -> FaultScenarioReport:
        """Replay numerical, masking, timezone, and WAL rollback fault scenarios."""
        checks: dict[str, bool] = {}
        details: dict[str, str] = {}
        store = AquacultureWalStore(":memory:")
        try:
            rule_v1 = store.get_active_rule()
            cfg = TidalSliceConfig(window_seconds=3600, window_end_utc=1_760_000_600)

            # 1. Five-topology parity + zero-weight/padding exclusion
            readings, end_utc = self.generate_synthetic_readings(48)
            parity = self.verify_five_topology_parity(readings, rule_v1, end_utc)
            checks["five_topology_parity"] = parity.all_matched
            details["five_topology_parity"] = f"max_param_diff={parity.max_param_diff:.2e}"

            # 2. Large baseline offset & constant reading safety
            offset_readings = [
                BuoyReadingInput("CAGE-OFF", "B1", "2025-10-09T02:00:00Z", 1, 1e6 + 1e-4, 33.5, 0.45, 1.0),
                BuoyReadingInput("CAGE-OFF", "B2", "2025-10-09T10:00:00+08:00", 2, 1e6 + 3e-4, 33.5, 0.45, 1.0),
                BuoyReadingInput("CAGE-OFF", "PAD", "2025-10-09T02:00:00Z", 3, 1e9, 1e9, 1e9, 0.0, moored=False, is_padding=True),
            ]
            offset_cfg = TidalSliceConfig(window_seconds=3600, window_end_utc=parse_utc_timestamp("2025-10-09T02:05:00Z")[0])
            batch = self._intake.ingest_batch(offset_readings, config=offset_cfg, micro_batch_size=3)
            scaled = self._filter.filter_and_scale(batch.all_samples, rule_v1)
            checks["large_offset_and_padding_mask"] = (
                scaled.active_count == 2
                and math.isfinite(scaled.do_stats.variance)
                and scaled.do_stats.variance > 0.0
                and abs(scaled.do_stats.mean - (1e6 + 2e-4)) < 1e-6
            )
            details["large_offset_and_padding_mask"] = f"mean={scaled.do_stats.mean}, var={scaled.do_stats.variance:.3e}"

            # 3. Extreme logits & all-masked batch safety
            probs, lp = shifted_softmax_probs([600.0, -600.0, 599.0])
            sig_hi, sig_lo = bounded_sigmoid(650.0), bounded_sigmoid(-650.0)
            empty_batch = self._intake.ingest_batch(
                [BuoyReadingInput("CAGE-E", "B1", "2025-10-09T02:00:00Z", 1, -999.0, 33.5, 0.4, 1.0)],
                config=offset_cfg,
            )
            empty_fold = self._fold.fold_summary(self._filter.filter_and_scale(empty_batch.all_samples, rule_v1))
            step_empty = self._stepper.step_from_fold(self._stepper.initial_state(rule_v1), empty_fold, rule_v1)
            checks["extreme_scale_and_empty_guard"] = (
                all(math.isfinite(p) for p in probs)
                and math.isfinite(lp)
                and sig_hi == 1.0
                and math.isfinite(sig_lo)
                and step_empty.skipped_empty
                and math.isfinite(step_empty.updated_state.respiration_rate)
            )
            details["extreme_scale_and_empty_guard"] = f"log_partition={lp:.2f}"

            # 4. Optimistic lock, rollback & stale state rejection
            state_v1 = self._stepper.initial_state(rule_v1)
            rule_v2, rev2 = store.register_rule_version({"learning_rate": 0.2}, expected_lock_rev=1)
            lock_blocked = False
            try:
                store.register_rule_version({"learning_rate": 0.3}, expected_lock_rev=1)
            except OptimisticLockConflictError:
                lock_blocked = True
            stale_blocked = False
            try:
                self._stepper.verify_alignment(state_v1, rule_v2)
            except StaleCalibrationStateError:
                stale_blocked = True
            rolled, _ = store.rollback_to_version(1, expected_lock_rev=rev2)
            checks["wal_lock_and_rollback_isolation"] = lock_blocked and stale_blocked and rolled.version == 1
            details["wal_lock_and_rollback_isolation"] = f"rolled_version={rolled.version}, fence_epoch={rolled.fence_epoch}"
        finally:
            store.close()

        return FaultScenarioReport(passed=all(checks.values()), checks=checks, details=details)
