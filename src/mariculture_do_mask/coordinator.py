"""End-to-end coordinator tying intake, masking, folding, gating, and WAL together."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from mariculture_do_mask.algal_anomaly_gate.service import AlgalAnomalyGateService
from mariculture_do_mask.aquaculture_wal.contracts import ShardEventResult
from mariculture_do_mask.aquaculture_wal.service import AquacultureWalStore
from mariculture_do_mask.buoy_probe_intake.contracts import (
    BuoyReadingInput,
    TidalSliceConfig,
)
from mariculture_do_mask.buoy_probe_intake.service import (
    BuoyProbeIntakeService,
    parse_utc_timestamp,
)
from mariculture_do_mask.effective_shard_reconcile import EffectiveShardReconciler
from mariculture_do_mask.oxygen_cage_fold.contracts import OxygenFoldResult
from mariculture_do_mask.oxygen_cage_fold.service import OxygenCageFoldService
from mariculture_do_mask.salinity_parity_check.service import SalinityParityCheckService
from mariculture_do_mask.tide_grad_stepper.service import TideGradStepperService
from mariculture_do_mask.zero_weight_filter.service import ZeroWeightFilterService


def load_default_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load runtime defaults from config/defaults.json if present."""
    candidate = (
        Path(config_path)
        if config_path
        else Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    )
    if candidate.is_file():
        return json.loads(candidate.read_text(encoding="utf-8"))
    return {
        "tidal_window_seconds": 3600,
        "default_micro_batch_size": 4,
        "max_buoy_slots_per_cage": 16,
        "missing_sentinels": [-999.0, -9999.0],
        "calibration": {},
    }


class MariculturePipelineCoordinator:
    """Coordinates offshore DO buoy fusion, training steps, retractions, and rollbacks."""

    def __init__(
        self,
        db_path: str = ":memory:",
        config_path: str | Path | None = None,
    ) -> None:
        self._cfg = load_default_config(config_path)
        cal_params = self._cfg.get("calibration") or {}
        self.wal = AquacultureWalStore(db_path=db_path, initial_params=cal_params)
        self.intake = BuoyProbeIntakeService(
            TidalSliceConfig(
                window_seconds=int(self._cfg.get("tidal_window_seconds", 3600)),
                max_slots_per_cage=int(self._cfg.get("max_buoy_slots_per_cage", 16)),
                missing_sentinels=tuple(float(x) for x in self._cfg.get("missing_sentinels", (-999.0, -9999.0))),
            )
        )
        self.filter_svc = ZeroWeightFilterService()
        self.fold_svc = OxygenCageFoldService()
        self.stepper = TideGradStepperService()
        self.gate = AlgalAnomalyGateService()
        self.parity = SalinityParityCheckService()
        self.reconciler = EffectiveShardReconciler(
            wal=self.wal,
            fold_svc=self.fold_svc,
            gate_svc=self.gate,
            stepper_svc=self.stepper,
            intake_svc=self.intake,
            filter_svc=self.filter_svc,
        )

        active_rule = self.wal.get_active_rule()
        self._model_state = self.stepper.initial_state(active_rule)
        self._fence_state = self.gate.initial_fence(active_rule)
        self._effective_snapshot: dict[str, Any] = self._build_effective_snapshot()

    def close(self) -> None:
        """Release SQLite WAL resources."""
        self.wal.close()

    def _tidal_config(self, window_end_utc: int) -> TidalSliceConfig:
        """Build the canonical tidal slice configuration from runtime defaults."""
        return TidalSliceConfig(
            window_seconds=int(self._cfg.get("tidal_window_seconds", 3600)),
            window_end_utc=window_end_utc,
            max_slots_per_cage=int(self._cfg.get("max_buoy_slots_per_cage", 16)),
            missing_sentinels=tuple(
                float(x) for x in self._cfg.get("missing_sentinels", (-999.0, -9999.0))
            ),
        )

    def _fold_readings(
        self,
        raw_readings: Iterable[BuoyReadingInput | Mapping[str, Any]],
        end_utc: int,
        rule: Any,
        micro_batch_size: int,
    ) -> tuple[list[BuoyReadingInput], Any, OxygenFoldResult, int, int]:
        """Run intake -> mask -> micro-batch fold -> merged shard fold."""
        cfg = self._tidal_config(end_utc)
        readings = self._to_inputs(raw_readings)
        batch = self.intake.ingest_batch(readings, config=cfg, micro_batch_size=micro_batch_size)
        sub_folds: list[OxygenFoldResult] = []
        for mb in batch.micro_batches:
            filtered = self.filter_svc.filter_and_scale(mb, rule)
            sub_folds.append(self.fold_svc.fold_summary(filtered))
        merged_fold = self.fold_svc.merge_folds(
            sub_folds,
            expected_version=rule.version,
            expected_digest=rule.rule_digest,
            expected_epoch=rule.fence_epoch,
        )
        return (
            readings,
            batch,
            merged_fold,
            int(batch.future_rejected_count),
            int(batch.padding_slot_count),
        )

    def _build_effective_snapshot(self, cage_id: str | None = None) -> dict[str, Any]:
        """Recompute the effective-caliber fold + bloom warnings from live heads.

        This is the single place where the three downstream outputs named in the
        task are brought back to the effective-shard caliber after a retract or
        backfill: oxygen fusion weights/features, algal-bloom warnings, and the
        ledger caliber versions. The coordinator's trained model and fence are
        used as the warning baseline; the gate auto-resets a stale fence when
        the active rule epoch moved.
        """
        rule = self.wal.get_active_rule()
        if cage_id is not None:
            cage_view = self.reconciler.build_cage_view(
                cage_id, rule=rule, model_state=self._model_state, force=True
            )
            snapshot = self.wal.get_caliber_snapshot()
            return {
                "scope": "CAGE",
                "cage_id": cage_id,
                "region_revision": snapshot.region_revision,
                "lock_rev": snapshot.lock_rev,
                "rule_version": rule.version,
                "rule_digest": rule.rule_digest,
                "fence_epoch": rule.fence_epoch,
                "cage": cage_view.to_dict(),
                "cages": [cage_view.to_dict()],
                "fold": {
                    "active_count": cage_view.active_count,
                    "masked_count": cage_view.masked_count,
                    "total_weight": cage_view.total_weight,
                    "global_do_mean": cage_view.do_mean,
                    "global_do_variance": cage_view.do_variance,
                    "global_oxygen_flux": cage_view.oxygen_flux,
                    "fold_digest": cage_view.fold_digest,
                },
                "bloom": {
                    "anomalous_cage_count": sum(1 for w in cage_view.warnings if w.flagged_anomalous),
                    "warnings": [
                        {
                            "cage_id": w.cage_id,
                            "bloom_probability": w.bloom_probability,
                            "raw_spike_logit": w.raw_spike_logit,
                            "flagged_anomalous": w.flagged_anomalous,
                            "retract_recommended": w.retract_recommended,
                            "attenuation_factor": w.attenuation_factor,
                        }
                        for w in cage_view.warnings
                    ],
                },
            }

        region_view, decision = self.reconciler.build_region_view(
            rule=rule,
            model_state=self._model_state,
            fence=self._fence_state,
        )
        # The region gate owns the EWMA fence evolution for reconciliation reads.
        self._fence_state = decision.updated_fence
        snapshot = self.wal.get_caliber_snapshot()
        return {
            "scope": "REGION",
            "region_revision": region_view.region_revision,
            "lock_rev": region_view.lock_rev,
            "rule_version": rule.version,
            "rule_digest": rule.rule_digest,
            "fence_epoch": rule.fence_epoch,
            "effective_shard_count": region_view.effective_shard_count,
            "caliber_excluded_shard_count": region_view.caliber_excluded_shard_count,
            "fold": {
                "active_count": region_view.active_count,
                "masked_count": region_view.masked_count,
                "total_weight": region_view.total_weight,
                "global_do_mean": region_view.global_do_mean,
                "global_do_variance": region_view.global_do_variance,
                "global_salinity_delta": region_view.global_salinity_delta,
                "global_current_delta": region_view.global_current_delta,
                "global_oxygen_flux": region_view.global_oxygen_flux,
                "fold_digest": region_view.fold_digest,
                "empty_degraded": region_view.active_count <= 0,
            },
            "bloom": {
                "anomalous_cage_count": region_view.anomalous_cage_count,
                "effective_attenuation": region_view.effective_attenuation,
                "fence_evaluated_cages": self._fence_state.evaluated_cages,
                "warnings": [
                    {
                        "cage_id": w.cage_id,
                        "bloom_probability": w.bloom_probability,
                        "raw_spike_logit": w.raw_spike_logit,
                        "softmax_share": w.softmax_share,
                        "flagged_anomalous": w.flagged_anomalous,
                        "retract_recommended": w.retract_recommended,
                        "attenuation_factor": w.attenuation_factor,
                    }
                    for w in region_view.warnings
                ],
            },
            "cages": [c.to_dict() for c in region_view.cage_views],
            "cage_revisions": dict(snapshot.cage_revisions),
        }

    def _boundary_payload(self, event: ShardEventResult) -> dict[str, Any]:
        """Shape a ledger event result into the API boundary/version block."""
        decision = self.reconciler.decision_from_event(event)
        return {
            "operation": decision.operation,
            "scope": decision.scope,
            "reason": decision.reason,
            "affected_cages": list(decision.affected_cages),
            "cage_revisions": dict(decision.cage_revisions),
            "region_revision": decision.region_revision,
            "lock_rev": decision.lock_rev,
            "reconcile_seq": decision.reconcile_seq,
            "applied": decision.applied,
            "deduplicated": decision.deduplicated,
        }

    def _to_inputs(self, raw_readings: Iterable[BuoyReadingInput | Mapping[str, Any]]) -> list[BuoyReadingInput]:
        out: list[BuoyReadingInput] = []
        for item in raw_readings:
            if isinstance(item, BuoyReadingInput):
                out.append(item)
            else:
                out.append(self.intake.build_reading(item))
        return out

    def ingest_shard(
        self,
        idempotency_key: str,
        cage_id: str,
        shard_id: str,
        raw_readings: Iterable[BuoyReadingInput | Mapping[str, Any]],
        window_end_utc: int | str,
        expected_lock_rev: int | None = None,
        micro_batch_size: int = 4,
    ) -> dict[str, Any]:
        """Normalize, mask, fold, and idempotently commit one buoy shard."""
        end_utc = window_end_utc if isinstance(window_end_utc, int) else parse_utc_timestamp(window_end_utc)[0]
        rule = self.wal.get_active_rule()
        # An explicit revision keeps optimistic 409 semantics; when omitted the
        # event transaction reads the current revision atomically and serializes
        # concurrent retract/backfill callers instead of failing on a stale read.
        lock_rev = int(expected_lock_rev) if expected_lock_rev is not None else None

        _readings, batch, merged_fold, future_rejected, padding_count = self._fold_readings(
            raw_readings, end_utc, rule, micro_batch_size
        )
        window_epoch = end_utc // self._cfg.get("tidal_window_seconds", 3600)
        event = self.reconciler.commit_ingest(
            idempotency_key=idempotency_key,
            cage_id=cage_id,
            shard_id=shard_id,
            window_epoch=window_epoch,
            rule=rule,
            payload=merged_fold.to_payload(),
            fold_digest=merged_fold.fold_digest,
            expected_lock_rev=lock_rev,
        )
        self._effective_snapshot = self._build_effective_snapshot()
        return {
            "commit_id": event.record.commit_id if event.record else event.head_commit_id,
            "deduplicated": event.deduplicated,
            "applied": event.applied,
            "lock_rev": event.lock_rev,
            "rule_version": rule.version,
            "fence_epoch": rule.fence_epoch,
            "fold_digest": merged_fold.fold_digest,
            "active_count": merged_fold.active_count,
            "masked_count": merged_fold.masked_count,
            "future_rejected_count": future_rejected,
            "padding_slot_count": padding_count,
            "global_do_mean": merged_fold.global_do_mean,
            "global_oxygen_flux": merged_fold.global_oxygen_flux,
            "shard_revision": event.revision,
            "boundary": self._boundary_payload(event),
            "effective": self._effective_snapshot,
        }

    def backfill_shard(
        self,
        idempotency_key: str,
        cage_id: str,
        shard_id: str,
        raw_readings: Iterable[BuoyReadingInput | Mapping[str, Any]],
        window_end_utc: int | str,
        expected_lock_rev: int | None = None,
        micro_batch_size: int = 4,
    ) -> dict[str, Any]:
        """Backfill a late shard version.

        The same ``(cage_id, shard_id)`` keeps exactly one effective contribution:
        the previous head is superseded inside the ledger transaction, and retrying
        the same idempotency key returns the original result without a second
        contribution. The oxygen weights, bloom warnings and ledger caliber are
        then rebuilt from the effective shard set.
        """
        end_utc = window_end_utc if isinstance(window_end_utc, int) else parse_utc_timestamp(window_end_utc)[0]
        rule = self.wal.get_active_rule()
        lock_rev = int(expected_lock_rev) if expected_lock_rev is not None else None

        _readings, batch, merged_fold, future_rejected, padding_count = self._fold_readings(
            raw_readings, end_utc, rule, micro_batch_size
        )
        window_epoch = end_utc // self._cfg.get("tidal_window_seconds", 3600)
        event = self.reconciler.backfill_shard(
            idempotency_key=idempotency_key,
            cage_id=cage_id,
            shard_id=shard_id,
            rule=rule,
            payload=merged_fold.to_payload(),
            fold_digest=merged_fold.fold_digest,
            window_epoch=window_epoch,
            expected_lock_rev=lock_rev,
        )
        self._effective_snapshot = self._build_effective_snapshot()
        return {
            "commit_id": event.record.commit_id if event.record else event.head_commit_id,
            "deduplicated": event.deduplicated,
            "applied": event.applied,
            "lock_rev": event.lock_rev,
            "rule_version": rule.version,
            "fence_epoch": rule.fence_epoch,
            "fold_digest": merged_fold.fold_digest,
            "active_count": merged_fold.active_count,
            "masked_count": merged_fold.masked_count,
            "future_rejected_count": future_rejected,
            "padding_slot_count": padding_count,
            "global_do_mean": merged_fold.global_do_mean,
            "global_oxygen_flux": merged_fold.global_oxygen_flux,
            "shard_revision": event.revision,
            "superseded_count": event.superseded_count,
            "supersedes_commit_id": event.previous_head_commit_id,
            "boundary": self._boundary_payload(event),
            "effective": self._effective_snapshot,
        }

    def reconcile_effective(self, cage_id: str | None = None) -> dict[str, Any]:
        """Recompute outputs from the effective shard caliber and record the boundary."""
        snapshot = self._build_effective_snapshot(cage_id=cage_id)
        self._effective_snapshot = (
            snapshot if cage_id is None else self._build_effective_snapshot()
        )
        rule = self.wal.get_active_rule()
        if cage_id is None:
            self.wal.record_reconcile_check(
                "REGION",
                tuple(c["cage_id"] for c in snapshot.get("cages", [])),
                rule,
                detail={"fold_digest": snapshot["fold"]["fold_digest"]},
            )
        else:
            self.wal.record_reconcile_check(
                "CAGE", (cage_id,), rule,
                detail={"fold_digest": snapshot["fold"]["fold_digest"]},
            )
        return {"reconciled": True, "scope": snapshot["scope"], "effective": snapshot}

    def get_effective_state(self, cage_id: str | None = None) -> dict[str, Any]:
        """Return the current effective-caliber view for one cage or the whole region."""
        if cage_id is not None:
            return self._build_effective_snapshot(cage_id=cage_id)
        return self._effective_snapshot

    # Natural-language aliases for the late-data 撤销/补录 workflow.
    def retract_late_shard(self, shard_id: str, **kwargs: Any) -> dict[str, Any]:
        """Alias for :meth:`retract_shard` (撤销迟到分片)."""
        return self.retract_shard(shard_id, **kwargs)

    def backfill_late_shard(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Alias for :meth:`backfill_shard` (补录迟到分片)."""
        return self.backfill_shard(*args, **kwargs)

    def rebuild_effective_caliber(self, cage_id: str | None = None) -> dict[str, Any]:
        """Alias for :meth:`reconcile_effective` (回到有效分片口径)."""
        return self.reconcile_effective(cage_id=cage_id)

    def ledger_history(
        self,
        cage_id: str | None = None,
        shard_id: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        """Return append-only shard version chains and reconciliation audit runs."""
        shard_versions: list[dict[str, Any]] = []
        if cage_id and shard_id:
            records = self.wal.list_shard_versions(cage_id, shard_id)
            shard_versions = [
                {
                    "commit_id": r.commit_id,
                    "idempotency_key": r.idempotency_key,
                    "cage_id": r.cage_id,
                    "shard_id": r.shard_id,
                    "shard_revision": r.shard_revision,
                    "status": r.status,
                    "source": r.source,
                    "effective": r.effective,
                    "supersedes_commit_id": r.supersedes_commit_id,
                    "rule_version": r.rule_version,
                    "fold_digest": r.fold_digest,
                    "created_utc": r.created_utc,
                }
                for r in records
            ]
        runs = [
            {
                "seq": run.reconcile_seq,
                "operation": run.operation,
                "scope": run.scope,
                "affected_cages": list(run.affected_cages),
                "shard_id": run.shard_id,
                "idempotency_key": run.idempotency_key,
                "region_revision": run.region_revision,
                "cage_revisions": dict(run.cage_revisions),
                "rule_version": run.rule_version,
                "fence_epoch": run.fence_epoch,
                "applied": run.applied,
                "created_utc": run.created_utc,
            }
            for run in self.wal.list_reconcile_runs(limit=max(1, min(int(limit), 500)))
        ]
        caliber = self.wal.get_caliber_snapshot()
        return {
            "shard_versions": shard_versions,
            "reconcile_runs": runs,
            "total_shard_versions": self.wal.count_shard_versions(),
            "total_reconcile_runs": self.wal.count_reconcile_runs(),
            "caliber": {
                "lock_rev": caliber.lock_rev,
                "fence_epoch": caliber.fence_epoch,
                "active_version": caliber.active_version,
                "rule_digest": caliber.rule_digest,
                "region_revision": caliber.region_revision,
                "cage_revisions": dict(caliber.cage_revisions),
            },
        }

    def _rebuild_active_fold(self) -> OxygenFoldResult:
        ledger = self.wal.get_ledger_state()
        rule = ledger.active_rule
        matching_folds: list[OxygenFoldResult] = []
        for shard in ledger.active_shards:
            payload = json.loads(shard.payload_json)
            if (
                int(payload.get("rule_version", -1)) == rule.version
                and str(payload.get("rule_digest", "")) == rule.rule_digest
                and int(payload.get("fence_epoch", -1)) == rule.fence_epoch
            ):
                matching_folds.append(self.fold_svc.fold_from_payload(payload))
        return self.fold_svc.merge_folds(
            matching_folds,
            expected_version=rule.version,
            expected_digest=rule.rule_digest,
            expected_epoch=rule.fence_epoch,
        )

    def train_step(
        self,
        target_do_flux: float | None = None,
        expected_lock_rev: int | None = None,
    ) -> dict[str, Any]:
        """Evaluate algal gate and run one clipped respiration-rate step over active shards."""
        ledger = self.wal.get_ledger_state()
        rule = ledger.active_rule
        lock_rev = ledger.lock_rev if expected_lock_rev is None else int(expected_lock_rev)
        merged_fold = self._rebuild_active_fold()

        gate_decision = self.gate.evaluate_fold(
            merged_fold,
            self._model_state,
            self._fence_state,
            rule,
            auto_reset_stale=True,
        )
        self._fence_state = gate_decision.updated_fence

        step_outcome = self.stepper.step_from_fold(
            self._model_state,
            merged_fold,
            rule,
            target_do_flux=target_do_flux,
            auto_reset_stale=True,
            anomaly_attenuation=gate_decision.effective_attenuation,
        )
        self._model_state = step_outcome.updated_state

        ckpt = self.wal.save_checkpoint(
            rule_version=rule.version,
            rule_digest=rule.rule_digest,
            fence_epoch=rule.fence_epoch,
            respiration_rate=self._model_state.respiration_rate,
            salinity_coef=self._model_state.salinity_coef,
            current_coef=self._model_state.current_coef,
            momentum={
                "mom_resp": self._model_state.mom_resp,
                "mom_sal": self._model_state.mom_sal,
                "mom_cur": self._model_state.mom_cur,
            },
            expected_lock_rev=lock_rev,
        )
        return {
            "checkpoint_id": ckpt.checkpoint_id,
            "lock_rev": ckpt.lock_rev,
            "rule_version": rule.version,
            "fence_epoch": rule.fence_epoch,
            "active_count": merged_fold.active_count,
            "fold_digest": merged_fold.fold_digest,
            "effective_attenuation": gate_decision.effective_attenuation,
            "anomalous_cage_count": gate_decision.anomalous_cage_count,
            "raw_grad_norm": step_outcome.raw_grad_norm,
            "clipped_grad_norm": step_outcome.clipped_grad_norm,
            "skipped_empty": step_outcome.skipped_empty,
            "respiration_rate": self._model_state.respiration_rate,
            "salinity_coef": self._model_state.salinity_coef,
            "current_coef": self._model_state.current_coef,
        }

    def update_calibration(
        self,
        param_overrides: Mapping[str, float],
        expected_lock_rev: int | None = None,
    ) -> dict[str, Any]:
        """Register a new calibration rule version and isolate stale accumulators."""
        lock_rev = self.wal.get_ledger_state().lock_rev if expected_lock_rev is None else int(expected_lock_rev)
        new_rule, new_rev = self.wal.register_rule_version(param_overrides, expected_lock_rev=lock_rev)
        self._model_state = self.stepper.reset_for_rule(self._model_state, new_rule)
        self._fence_state = self.gate.reset_fence(new_rule)
        self.reconciler.invalidate_cage_cache()
        self._effective_snapshot = self._build_effective_snapshot()
        region_rev = self.wal.get_caliber_snapshot().region_revision
        boundary = self.reconciler.rule_boundary_decision(
            "RULE_VERSION", new_rule, new_rev, region_rev
        )
        return {
            "rule_version": new_rule.version,
            "rule_digest": new_rule.rule_digest,
            "fence_epoch": new_rule.fence_epoch,
            "lock_rev": new_rev,
            "momentum_isolated": True,
            "scope": "REGION",
            "region_revision": region_rev,
            "boundary": {
                "operation": boundary.operation,
                "scope": boundary.scope,
                "reason": boundary.reason,
                "affected_cages": list(boundary.affected_cages),
                "cage_revisions": dict(boundary.cage_revisions),
                "region_revision": boundary.region_revision,
                "lock_rev": boundary.lock_rev,
                "rule_version": boundary.rule_version,
                "fence_epoch": boundary.fence_epoch,
            },
            "effective": self._effective_snapshot,
        }

    def rollback_calibration(
        self,
        target_version: int,
        expected_lock_rev: int | None = None,
    ) -> dict[str, Any]:
        """Roll back calibration rules and isolate all stale momentum and fence caches."""
        lock_rev = self.wal.get_ledger_state().lock_rev if expected_lock_rev is None else int(expected_lock_rev)
        rolled_rule, new_rev = self.wal.rollback_to_version(target_version, expected_lock_rev=lock_rev)
        self._model_state = self.stepper.reset_for_rule(self._model_state, rolled_rule)
        self._fence_state = self.gate.reset_fence(rolled_rule)
        self.reconciler.invalidate_cage_cache()
        self._effective_snapshot = self._build_effective_snapshot()
        region_rev = self.wal.get_caliber_snapshot().region_revision
        boundary = self.reconciler.rule_boundary_decision(
            "RULE_ROLLBACK", rolled_rule, new_rev, region_rev
        )
        return {
            "rolled_back_to_version": rolled_rule.version,
            "rule_digest": rolled_rule.rule_digest,
            "fence_epoch": rolled_rule.fence_epoch,
            "lock_rev": new_rev,
            "stale_state_isolated": True,
            "scope": "REGION",
            "region_revision": region_rev,
            "boundary": {
                "operation": boundary.operation,
                "scope": boundary.scope,
                "reason": boundary.reason,
                "affected_cages": list(boundary.affected_cages),
                "cage_revisions": dict(boundary.cage_revisions),
                "region_revision": boundary.region_revision,
                "lock_rev": boundary.lock_rev,
                "rule_version": boundary.rule_version,
                "fence_epoch": boundary.fence_epoch,
            },
            "effective": self._effective_snapshot,
        }

    def retract_shard(
        self,
        shard_id: str,
        expected_lock_rev: int | None = None,
        cage_id: str | None = None,
    ) -> dict[str, Any]:
        """Retract the effective late/corrupted shard and rebuild all downstream outputs.

        The ledger transition is the head-aware atomic state machine; afterwards the
        oxygen fold weights, algal-bloom warnings and ledger caliber are recomputed
        from the remaining effective shards so no output keeps the old reading.
        """
        # None means "serialize on the current revision inside the transaction"
        # (concurrency-safe retract/backfill); an explicit rev keeps 409 semantics.
        event = self.reconciler.retract_shard(
            shard_id,
            cage_id=cage_id,
            expected_lock_rev=int(expected_lock_rev) if expected_lock_rev is not None else None,
        )
        self._effective_snapshot = self._build_effective_snapshot()
        snap = self._effective_snapshot
        return {
            "shard_id": shard_id,
            "cage_id": event.cage_id or cage_id,
            "retracted_count": event.retracted_count,
            "applied": event.applied,
            "lock_rev": event.lock_rev,
            "remaining_active_count": int(snap["fold"]["active_count"]),
            "rebuilt_fold_digest": snap["fold"]["fold_digest"],
            "scope": event.scope,
            "boundary": self._boundary_payload(event),
            "effective": snap,
        }

    def get_state(self) -> dict[str, Any]:
        """Return read-consistent ledger and model diagnostics."""
        ledger = self.wal.get_ledger_state()
        return {
            "journal_mode": ledger.journal_mode,
            "lock_rev": ledger.lock_rev,
            "fence_epoch": ledger.fence_epoch,
            "active_rule": asdict(ledger.active_rule),
            "active_shard_count": len(ledger.active_shards),
            "retracted_shard_count": len(ledger.retracted_shards),
            "model_state": asdict(self._model_state),
            "fence_state": asdict(self._fence_state),
            "effective_caliber": self._effective_snapshot,
            "reconcile_runs": [
                {
                    "seq": run.reconcile_seq,
                    "operation": run.operation,
                    "scope": run.scope,
                    "affected_cages": list(run.affected_cages),
                    "region_revision": run.region_revision,
                    "applied": run.applied,
                }
                for run in self.wal.list_reconcile_runs(limit=20)
            ],
        }

    def run_demo(self) -> dict[str, Any]:
        """Execute a complete offshore cage pipeline walkthrough with replay and rollback."""
        readings, end_utc = self.parity.generate_synthetic_readings(24)
        parity_report = self.parity.verify_five_topology_parity(
            readings,
            self.wal.get_active_rule(),
            end_utc,
        )
        first_ingest = self.ingest_shard("demo-key-1", "CAGE-01", "SHARD-A", readings[:12], end_utc)
        replay_ingest = self.ingest_shard("demo-key-1", "CAGE-01", "SHARD-A", readings[:12], end_utc)
        second_ingest = self.ingest_shard("demo-key-2", "CAGE-02", "SHARD-B", readings[12:], end_utc)
        step_res = self.train_step(target_do_flux=6.1)
        retract_res = self.retract_shard("SHARD-B")
        upgrade_res = self.update_calibration({"learning_rate": 0.14})
        rollback_res = self.rollback_calibration(1)
        return {
            "parity_matched": parity_report.all_matched,
            "first_ingest": first_ingest,
            "idempotent_replay_deduplicated": replay_ingest["deduplicated"],
            "second_ingest": second_ingest,
            "train_step": step_res,
            "retract": retract_res,
            "upgrade": upgrade_res,
            "rollback": rollback_res,
            "final_state": self.get_state(),
        }
