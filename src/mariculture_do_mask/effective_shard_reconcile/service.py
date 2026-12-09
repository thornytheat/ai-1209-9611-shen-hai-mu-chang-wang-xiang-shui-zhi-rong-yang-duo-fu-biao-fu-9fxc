"""Effective-shard reconciliation service.

This is the domain layer that closes the gap described by the task: after a
late shard is retracted or backfilled, the oxygen fusion weights, algal-bloom
warnings and reconciliation ledger must all be rebuilt from the *effective
shard caliber* (one current version per ``(cage_id, shard_id)``).

Guarantees provided here:

* **Single contribution per shard** -- the WAL state machine keeps one active
  head per shard key; same-key backfill retries are idempotent.
* **Concurrent 撤补 safety** -- every state transition is one
  ``BEGIN IMMEDIATE`` transaction on the ledger and the store holds a process
  write lock; callers without an explicit expected revision never race.
* **Boundary determination** -- a single-cage event is ``CAGE`` scoped and only
  that cage's view is invalidated/rebuilt; multi-cage shards, cross-cage
  reconciliations and rule version changes are ``REGION`` scoped and advance
  the region caliber, fencing the whole region to the new reading set.
* **Bounded catch-up** -- a streaming 1000-reading reduction stays inside the
  2 s / 4 MiB traced-memory budgets.
"""

from __future__ import annotations

import json
import threading
import time
import tracemalloc
from typing import Any, Callable, Mapping, Sequence

from mariculture_do_mask.algal_anomaly_gate.contracts import AlgalGateDecision
from mariculture_do_mask.algal_anomaly_gate.service import AlgalAnomalyGateService
from mariculture_do_mask.aquaculture_wal.contracts import (
    CalibrationRuleSet,
    ShardEventResult,
)
from mariculture_do_mask.aquaculture_wal.service import (
    AquacultureWalStore,
    cages_from_payload,
)
from mariculture_do_mask.buoy_probe_intake.contracts import BuoyReadingInput, TidalSliceConfig
from mariculture_do_mask.buoy_probe_intake.service import BuoyProbeIntakeService, parse_utc_timestamp
from mariculture_do_mask.oxygen_cage_fold.contracts import (
    CageAccumulatorRecord,
    OxygenFoldResult,
)
from mariculture_do_mask.oxygen_cage_fold.service import OxygenCageFoldService
from mariculture_do_mask.tide_grad_stepper.contracts import RespirationModelState
from mariculture_do_mask.tide_grad_stepper.service import TideGradStepperService
from mariculture_do_mask.zero_weight_filter.service import ZeroWeightFilterService

from .contracts import (
    CATCH_UP_ITEM_BUDGET,
    CATCH_UP_MEMORY_BUDGET_BYTES,
    CATCH_UP_TIME_BUDGET_SECONDS,
    EVENT_BACKFILL,
    EVENT_INGEST,
    EVENT_RECONCILE,
    EVENT_RETRACT,
    SCOPE_CAGE,
    SCOPE_REGION,
    BoundaryDecision,
    CageEffectiveView,
    CatchUpReport,
    BloomWarning,
    ReconciliationReport,
    RegionEffectiveView,
)


def _warning_from_assessment(assessment: Any) -> BloomWarning:
    return BloomWarning(
        cage_id=str(assessment.cage_id),
        raw_spike_logit=float(assessment.raw_spike_logit),
        bloom_probability=float(assessment.bloom_probability),
        softmax_share=float(assessment.softmax_share),
        attenuation_factor=float(assessment.attenuation_factor),
        flagged_anomalous=bool(assessment.flagged_anomalous),
        retract_recommended=bool(assessment.retract_recommended),
    )


class EffectiveShardReconciler:
    """Rebuilds and serves effective-caliber folds, bloom warnings, and boundaries."""

    def __init__(
        self,
        wal: AquacultureWalStore,
        fold_svc: OxygenCageFoldService | None = None,
        gate_svc: AlgalAnomalyGateService | None = None,
        stepper_svc: TideGradStepperService | None = None,
        intake_svc: BuoyProbeIntakeService | None = None,
        filter_svc: ZeroWeightFilterService | None = None,
    ) -> None:
        self.wal = wal
        self.fold_svc = fold_svc or OxygenCageFoldService()
        self.gate_svc = gate_svc or AlgalAnomalyGateService()
        self.stepper_svc = stepper_svc or TideGradStepperService()
        self.intake_svc = intake_svc or BuoyProbeIntakeService()
        self.filter_svc = filter_svc or ZeroWeightFilterService()
        self._cache_lock = threading.RLock()
        self._cage_cache: dict[str, CageEffectiveView] = {}
        self._fence: Any = None

    # ------------------------------------------------------------------
    # Boundary determination
    # ------------------------------------------------------------------

    @staticmethod
    def classify_boundary(
        operation: str,
        affected_cages: Sequence[str],
        *,
        rule_changed: bool = False,
        force_region: bool = False,
    ) -> tuple[str, str]:
        """Return ``(scope, reason)`` for a mutation's effective blast radius."""
        cages = tuple(dict.fromkeys(c for c in affected_cages if str(c).strip()))
        if force_region or rule_changed or operation == "RULE_VERSION":
            return SCOPE_REGION, "rule_version_or_forced_region_caliber"
        if len(cages) >= 2:
            return SCOPE_REGION, "shard_touches_multiple_cages"
        if len(cages) == 1:
            return SCOPE_CAGE, "single_cage_shard"
        return SCOPE_CAGE, "no_cage_payload_defaults_to_declared_cage"

    def decision_from_event(
        self,
        event: ShardEventResult,
        *,
        reason: str | None = None,
        rule_changed: bool = False,
        force_region: bool = False,
    ) -> BoundaryDecision:
        scope, classified_reason = self.classify_boundary(
            event.operation,
            event.affected_cages,
            rule_changed=rule_changed,
            force_region=force_region,
        )
        # The ledger already applied its own heuristic; an explicit classifier wins
        # when it upgrades the scope (e.g. a cross-cage reconcile request).
        if event.scope == SCOPE_REGION and scope == SCOPE_CAGE and not force_region and not rule_changed:
            scope = SCOPE_REGION
            classified_reason = "ledger_classified_multi_cage"
        active_rule = self.wal.get_active_rule()
        return BoundaryDecision(
            operation=event.operation,
            scope=scope,
            reason=reason or classified_reason,
            shard_id=event.shard_id,
            cage_id=event.cage_id,
            affected_cages=tuple(event.affected_cages),
            cage_revisions=dict(event.cage_revisions),
            region_revision=event.region_revision,
            lock_rev=event.lock_rev,
            reconcile_seq=event.reconcile_seq,
            rule_version=event.rule_version,
            rule_digest=active_rule.rule_digest if event.rule_version == active_rule.version else "",
            fence_epoch=event.fence_epoch,
            applied=event.applied,
            deduplicated=event.deduplicated,
        )

    def rule_boundary_decision(
        self,
        operation: str,
        rule: CalibrationRuleSet,
        lock_rev: int,
        region_revision: int,
    ) -> BoundaryDecision:
        """Build the REGION boundary emitted by a rule publish/rollback."""
        snapshot = self.wal.get_caliber_snapshot()
        return BoundaryDecision(
            operation=operation,
            scope=SCOPE_REGION,
            reason="calibration_rule_version_changed_requires_region_wide_caliber",
            affected_cages=tuple(cage for cage, _ in snapshot.cage_revisions),
            cage_revisions=dict(snapshot.cage_revisions),
            region_revision=region_revision,
            lock_rev=lock_rev,
            reconcile_seq=0,
            rule_version=rule.version,
            rule_digest=rule.rule_digest,
            fence_epoch=rule.fence_epoch,
            applied=True,
        )

    # ------------------------------------------------------------------
    # Shard pipeline (raw readings -> deterministic fold payload)
    # ------------------------------------------------------------------

    def build_shard_fold(
        self,
        raw_readings: Sequence[BuoyReadingInput | Mapping[str, Any]],
        window_end_utc: int | str,
        rule: CalibrationRuleSet,
        micro_batch_size: int = 4,
        *,
        window_seconds: int = 3600,
        max_slots_per_cage: int = 16,
        missing_sentinels: tuple[float, ...] = (-999.0, -9999.0),
    ) -> OxygenFoldResult:
        """Normalize, mask, fold and merge one shard's readings into a fold."""
        end_utc = (
            window_end_utc
            if isinstance(window_end_utc, int)
            else parse_utc_timestamp(str(window_end_utc))[0]
        )
        cfg = TidalSliceConfig(
            window_seconds=window_seconds,
            window_end_utc=end_utc,
            max_slots_per_cage=max_slots_per_cage,
            missing_sentinels=tuple(float(x) for x in missing_sentinels),
        )
        inputs: list[BuoyReadingInput] = []
        for item in raw_readings:
            inputs.append(item if isinstance(item, BuoyReadingInput) else self.intake_svc.build_reading(item))
        batch = self.intake_svc.ingest_batch(
            inputs, config=cfg, micro_batch_size=max(1, int(micro_batch_size))
        )
        sub_folds = [
            self.fold_svc.fold_summary(self.filter_svc.filter_and_scale(mb, rule))
            for mb in batch.micro_batches
        ]
        return self.fold_svc.merge_folds(
            sub_folds,
            expected_version=rule.version,
            expected_digest=rule.rule_digest,
            expected_epoch=rule.fence_epoch,
        )

    # ------------------------------------------------------------------
    # Ledger event wrappers (concurrency-safe state machine)
    # ------------------------------------------------------------------

    def commit_ingest(
        self,
        *,
        idempotency_key: str,
        cage_id: str,
        shard_id: str,
        window_epoch: int,
        rule: CalibrationRuleSet,
        payload: Mapping[str, Any],
        fold_digest: str,
        expected_lock_rev: int | None = None,
    ) -> ShardEventResult:
        return self.wal.apply_shard_event(
            operation=EVENT_INGEST,
            idempotency_key=idempotency_key,
            cage_id=cage_id,
            shard_id=shard_id,
            window_epoch=window_epoch,
            rule_version=rule.version,
            payload=payload,
            fold_digest=fold_digest,
            expected_lock_rev=expected_lock_rev,
            source=EVENT_INGEST,
        )

    def backfill_shard(
        self,
        *,
        idempotency_key: str,
        cage_id: str,
        shard_id: str,
        rule: CalibrationRuleSet,
        payload: Mapping[str, Any],
        fold_digest: str,
        window_epoch: int | None = None,
        expected_lock_rev: int | None = None,
    ) -> ShardEventResult:
        """Apply a late shard backfill; same shard key keeps exactly one contribution."""
        return self.wal.apply_shard_event(
            operation=EVENT_BACKFILL,
            idempotency_key=idempotency_key,
            cage_id=cage_id,
            shard_id=shard_id,
            window_epoch=window_epoch if window_epoch is not None else 0,
            rule_version=rule.version,
            payload=payload,
            fold_digest=fold_digest,
            expected_lock_rev=expected_lock_rev,
            source=EVENT_BACKFILL,
        )

    def retract_shard(
        self,
        shard_id: str,
        cage_id: str | None = None,
        expected_lock_rev: int | None = None,
    ) -> ShardEventResult:
        """Retract the current effective version of a shard (idempotent no-op if absent)."""
        return self.wal.apply_shard_event(
            operation=EVENT_RETRACT,
            idempotency_key="",
            cage_id=cage_id or "",
            shard_id=shard_id,
            window_epoch=None,
            rule_version=None,
            payload=None,
            fold_digest="",
            expected_lock_rev=expected_lock_rev,
        )

    # ------------------------------------------------------------------
    # Effective-caliber reads
    # ------------------------------------------------------------------

    def load_region_fold(
        self, rule: CalibrationRuleSet | None = None
    ) -> tuple[OxygenFoldResult, int, int]:
        """Merge all currently effective shard payloads under the active rule.

        Returns ``(fold, aligned_shard_count, caliber_excluded_count)``.
        Shards bound to another rule version/digest/epoch are history only and
        never leak into the current caliber.
        """
        active_rule = rule or self.wal.get_active_rule()
        records = self.wal.list_effective_shards()
        folds: list[OxygenFoldResult] = []
        excluded = 0
        for record in records:
            try:
                payload = json.loads(record.payload_json)
            except (ValueError, TypeError):
                excluded += 1
                continue
            if (
                int(payload.get("rule_version", -1)) == active_rule.version
                and str(payload.get("rule_digest", "")) == active_rule.rule_digest
                and int(payload.get("fence_epoch", -1)) == active_rule.fence_epoch
            ):
                folds.append(self.fold_svc.fold_from_payload(payload))
            else:
                excluded += 1
        fold = self.fold_svc.merge_folds(
            folds,
            expected_version=active_rule.version,
            expected_digest=active_rule.rule_digest,
            expected_epoch=active_rule.fence_epoch,
        )
        return fold, len(folds), excluded

    def build_cage_fold(
        self, cage_id: str, rule: CalibrationRuleSet | None = None
    ) -> OxygenFoldResult:
        """Recompute one cage's fold by merging its accumulator slices across effective shards.

        Each effective shard payload contributes at most one accumulator slice for
        the cage; the slices are merged through the same associative fold operator
        as the region merge so the cage has exactly one canonical bucket and its
        digest matches the cage slice of the region fold.
        """
        active_rule = rule or self.wal.get_active_rule()
        slice_folds: list[OxygenFoldResult] = []
        for record in self.wal.list_effective_shards():
            payload = json.loads(record.payload_json)
            if (
                int(payload.get("rule_version", -1)) != active_rule.version
                or str(payload.get("rule_digest", "")) != active_rule.rule_digest
                or int(payload.get("fence_epoch", -1)) != active_rule.fence_epoch
            ):
                continue
            cage_accs: list[CageAccumulatorRecord] = []
            for item in payload.get("accumulators", []):
                if isinstance(item, Mapping) and str(item.get("cage_id", "")) == cage_id:
                    cage_accs.append(
                        CageAccumulatorRecord(
                            cage_id=cage_id,
                            active_count=int(item["active_count"]),
                            masked_count=int(item["masked_count"]),
                            sum_weight_dec=str(item["sum_weight_dec"]),
                            sum_do_dec=str(item["sum_do_dec"]),
                            sum_do_sq_dec=str(item["sum_do_sq_dec"]),
                            sum_sal_delta_dec=str(item["sum_sal_delta_dec"]),
                            sum_cur_delta_dec=str(item["sum_cur_delta_dec"]),
                            sum_flux_dec=str(item["sum_flux_dec"]),
                        )
                    )
            if cage_accs:
                slice_folds.append(
                    self.fold_svc.fold_from_accumulators(
                        cage_accs,
                        active_rule.version,
                        active_rule.rule_digest,
                        active_rule.fence_epoch,
                    )
                )
        return self.fold_svc.merge_folds(
            slice_folds,
            expected_version=active_rule.version,
            expected_digest=active_rule.rule_digest,
            expected_epoch=active_rule.fence_epoch,
        )

    def build_cage_view(
        self,
        cage_id: str,
        rule: CalibrationRuleSet | None = None,
        model_state: RespirationModelState | None = None,
        *,
        force: bool = False,
    ) -> CageEffectiveView:
        """Build (or return the revision-cached) serve-ready view for one cage."""
        active_rule = rule or self.wal.get_active_rule()
        snapshot = self.wal.get_caliber_snapshot()
        cage_revision = dict(snapshot.cage_revisions).get(cage_id, 0)
        with self._cache_lock:
            cached = self._cage_cache.get(cage_id)
            if (
                not force
                and cached is not None
                and cached.cage_revision == cage_revision
                and cached.rule_version == active_rule.version
                and cached.rule_digest == active_rule.rule_digest
                and cached.fence_epoch == active_rule.fence_epoch
            ):
                return cached

        cage_fold = self.build_cage_fold(cage_id, active_rule)
        state = model_state or self.stepper_svc.initial_state(active_rule)
        fence = self.gate_svc.initial_fence(active_rule)
        decision = self.gate_svc.evaluate_fold(cage_fold, state, fence, active_rule)
        warnings = tuple(_warning_from_assessment(a) for a in decision.assessments)
        effective_shard_count = sum(
            1
            for record in self.wal.list_effective_shards()
            if cage_id in cages_from_payload(record.payload_json)
        )
        view = CageEffectiveView(
            cage_id=cage_id,
            cage_revision=cage_revision,
            rule_version=active_rule.version,
            rule_digest=active_rule.rule_digest,
            fence_epoch=active_rule.fence_epoch,
            effective_shard_count=effective_shard_count,
            active_count=cage_fold.active_count,
            masked_count=cage_fold.masked_count,
            total_weight=cage_fold.total_weight,
            do_mean=cage_fold.global_do_mean,
            do_variance=cage_fold.global_do_variance,
            salinity_delta=cage_fold.global_salinity_delta,
            current_delta=cage_fold.global_current_delta,
            oxygen_flux=cage_fold.global_oxygen_flux,
            fold_digest=cage_fold.fold_digest,
            available=True,
            warnings=warnings,
        )
        with self._cache_lock:
            self._cage_cache[cage_id] = view
        return view

    def invalidate_cage_cache(self, cage_id: str | None = None) -> None:
        """Drop cached cage views (all cages when cage_id is None, e.g. rule change)."""
        with self._cache_lock:
            if cage_id is None:
                self._cage_cache.clear()
            else:
                self._cage_cache.pop(cage_id, None)

    def build_region_view(
        self,
        rule: CalibrationRuleSet | None = None,
        model_state: RespirationModelState | None = None,
        fence: Any = None,
    ) -> tuple[RegionEffectiveView, AlgalGateDecision]:
        """Recompute the region fold and cross-cage bloom warning under the effective caliber."""
        active_rule = rule or self.wal.get_active_rule()
        snapshot = self.wal.get_caliber_snapshot()
        fold, aligned_count, excluded = self.load_region_fold(active_rule)
        state = model_state or self.stepper_svc.initial_state(active_rule)
        active_fence = fence if fence is not None else (
            self._fence if self._fence is not None else self.gate_svc.initial_fence(active_rule)
        )
        decision = self.gate_svc.evaluate_fold(
            fold, state, active_fence, active_rule, auto_reset_stale=True
        )
        self._fence = decision.updated_fence

        cage_views: list[CageEffectiveView] = []
        for cage_fold in fold.cage_folds:
            cage_views.append(
                self.build_cage_view(cage_fold.cage_id, active_rule, model_state=state)
            )
        warnings = tuple(_warning_from_assessment(a) for a in decision.assessments)
        view = RegionEffectiveView(
            region_revision=snapshot.region_revision,
            lock_rev=snapshot.lock_rev,
            rule_version=active_rule.version,
            rule_digest=active_rule.rule_digest,
            fence_epoch=active_rule.fence_epoch,
            effective_shard_count=aligned_count,
            caliber_excluded_shard_count=excluded,
            active_count=fold.active_count,
            masked_count=fold.masked_count,
            total_weight=fold.total_weight,
            global_do_mean=fold.global_do_mean,
            global_do_variance=fold.global_do_variance,
            global_salinity_delta=fold.global_salinity_delta,
            global_current_delta=fold.global_current_delta,
            global_oxygen_flux=fold.global_oxygen_flux,
            fold_digest=fold.fold_digest,
            anomalous_cage_count=decision.anomalous_cage_count,
            effective_attenuation=decision.effective_attenuation,
            available=True,
            cage_views=tuple(cage_views),
            warnings=warnings,
        )
        return view, decision

    # ------------------------------------------------------------------
    # High-level reconciliation
    # ------------------------------------------------------------------

    def reconcile(
        self,
        cage_id: str | None = None,
        rule: CalibrationRuleSet | None = None,
        model_state: RespirationModelState | None = None,
        fence: Any = None,
        *,
        record_audit: bool = True,
    ) -> ReconciliationReport | CageEffectiveView:
        """Replay effective shards into fresh weights/warnings and record the boundary."""
        started = time.perf_counter()
        active_rule = rule or self.wal.get_active_rule()
        if cage_id is not None:
            view = self.build_cage_view(cage_id, active_rule, model_state, force=True)
            if record_audit:
                self.wal.record_reconcile_check(
                    SCOPE_CAGE, (cage_id,), active_rule,
                    detail={"cage_revision": view.cage_revision, "fold_digest": view.fold_digest},
                )
            return view

        region_view, _decision = self.build_region_view(active_rule, model_state, fence)
        boundary = BoundaryDecision(
            operation=EVENT_RECONCILE,
            scope=SCOPE_REGION,
            reason="explicit_region_reconcile_from_effective_shards",
            affected_cages=tuple(c.cage_id for c in region_view.cage_views),
            cage_revisions={c.cage_id: c.cage_revision for c in region_view.cage_views},
            region_revision=region_view.region_revision,
            lock_rev=region_view.lock_rev,
            rule_version=active_rule.version,
            rule_digest=active_rule.rule_digest,
            fence_epoch=active_rule.fence_epoch,
            applied=True,
        )
        seq = 0
        if record_audit:
            seq = self.wal.record_reconcile_check(
                SCOPE_REGION,
                boundary.affected_cages,
                active_rule,
                detail={"fold_digest": region_view.fold_digest},
            )
        duration = time.perf_counter() - started
        return ReconciliationReport(
            boundary=boundary,
            region=region_view,
            active_shard_count=region_view.effective_shard_count,
            shard_version_count=self.wal.count_shard_versions(),
            reconcile_run_seq=seq,
            duration_seconds=duration,
        )

    def apply_and_report(
        self,
        event: ShardEventResult,
        *,
        rule: CalibrationRuleSet | None = None,
        model_state: RespirationModelState | None = None,
        fence: Any = None,
        reason: str | None = None,
    ) -> ReconciliationReport:
        """Wrap a ledger event with its boundary decision and refreshed outputs."""
        started = time.perf_counter()
        active_rule = rule or self.wal.get_active_rule()
        boundary = self.decision_from_event(event, reason=reason)
        # The mutation changed exactly the affected cages' revisions; drop their
        # cached views so the next read rebuilds only those cages.
        for cage in event.affected_cages:
            self.invalidate_cage_cache(cage)
        region_view, _decision = self.build_region_view(active_rule, model_state, fence)
        duration = time.perf_counter() - started
        return ReconciliationReport(
            boundary=boundary,
            region=region_view,
            active_shard_count=len(self.wal.list_effective_shards()),
            shard_version_count=self.wal.count_shard_versions(),
            reconcile_run_seq=event.reconcile_seq,
            duration_seconds=duration,
        )

    # ------------------------------------------------------------------
    # Performance SLA probe: 1000 readings catch-up, streaming + bounded memory
    # ------------------------------------------------------------------

    def stream_catch_up(
        self,
        readings: Sequence[BuoyReadingInput],
        window_end_utc: int,
        rule: CalibrationRuleSet | None = None,
        micro_batch_size: int = 16,
    ) -> tuple[OxygenFoldResult, float, int, int]:
        """Stream readings through mask/fold with an incremental running merge.

        Returns ``(fold, elapsed_seconds, peak_traced_bytes, shard_count)``.
        Only the running accumulator and one micro-batch are retained, giving
        O(batch + cages) live working set rather than O(N) folded shards.
        """
        active_rule = rule or CalibrationRuleSet(version=1, rule_digest="catchup-v1", fence_epoch=1)
        cfg = TidalSliceConfig(window_seconds=3600, window_end_utc=int(window_end_utc))
        tracemalloc.start()
        started = time.perf_counter()
        running: OxygenFoldResult | None = None
        shard_count = 0
        for idx in range(0, len(readings), max(1, int(micro_batch_size))):
            chunk = readings[idx : idx + micro_batch_size]
            batch = self.intake_svc.ingest_batch(
                chunk, config=cfg, micro_batch_size=max(1, int(micro_batch_size))
            )
            sub_folds = [
                self.fold_svc.fold_summary(self.filter_svc.filter_and_scale(mb, active_rule))
                for mb in batch.micro_batches
            ]
            chunk_fold = self.fold_svc.merge_folds(
                sub_folds,
                expected_version=active_rule.version,
                expected_digest=active_rule.rule_digest,
                expected_epoch=active_rule.fence_epoch,
            )
            if running is None:
                running = chunk_fold
            else:
                running = self.fold_svc.merge_folds(
                    [running, chunk_fold],
                    expected_version=active_rule.version,
                    expected_digest=active_rule.rule_digest,
                    expected_epoch=active_rule.fence_epoch,
                )
            shard_count += 1
        elapsed = time.perf_counter() - started
        _current, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert running is not None
        return running, elapsed, int(peak_bytes), shard_count

    def run_catch_up_benchmark(
        self,
        items: int = CATCH_UP_ITEM_BUDGET,
        micro_batch_size: int = 16,
        seed: int = 9611,
    ) -> CatchUpReport:
        """Generate ``items`` deterministic readings and verify the 2 s / 4 MiB SLA."""
        # Imported lazily so the reconciliation package stays usable without the
        # parity probe's generator.
        from mariculture_do_mask.salinity_parity_check.service import SalinityParityCheckService

        items = max(1, int(items))
        readings, end_utc = SalinityParityCheckService().generate_synthetic_readings(items, seed=seed)
        rule = CalibrationRuleSet(version=1, rule_digest="catchup-v1", fence_epoch=1)
        fold, elapsed, peak_bytes, shard_count = self.stream_catch_up(
            readings, end_utc, rule=rule, micro_batch_size=micro_batch_size
        )
        within_time = elapsed <= CATCH_UP_TIME_BUDGET_SECONDS
        within_memory = peak_bytes <= CATCH_UP_MEMORY_BUDGET_BYTES
        return CatchUpReport(
            items=items,
            micro_batch_size=int(micro_batch_size),
            shard_count=shard_count,
            elapsed_seconds=elapsed,
            peak_memory_bytes=peak_bytes,
            peak_memory_mib=peak_bytes / (1024.0 * 1024.0),
            time_budget_seconds=CATCH_UP_TIME_BUDGET_SECONDS,
            memory_budget_bytes=CATCH_UP_MEMORY_BUDGET_BYTES,
            within_time_budget=within_time,
            within_memory_budget=within_memory,
            passed=within_time and within_memory,
            fold_digest=fold.fold_digest,
            active_count=fold.active_count,
        )
