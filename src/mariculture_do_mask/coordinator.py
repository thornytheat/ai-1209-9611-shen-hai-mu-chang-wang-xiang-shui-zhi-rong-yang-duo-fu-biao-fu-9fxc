"""End-to-end coordinator tying intake, masking, folding, gating, and WAL together."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from mariculture_do_mask.algal_anomaly_gate.service import AlgalAnomalyGateService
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

        active_rule = self.wal.get_active_rule()
        self._model_state = self.stepper.initial_state(active_rule)
        self._fence_state = self.gate.initial_fence(active_rule)

    def close(self) -> None:
        """Release SQLite WAL resources."""
        self.wal.close()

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
        ledger = self.wal.get_ledger_state()
        lock_rev = ledger.lock_rev if expected_lock_rev is None else int(expected_lock_rev)

        cfg = TidalSliceConfig(
            window_seconds=int(self._cfg.get("tidal_window_seconds", 3600)),
            window_end_utc=end_utc,
            max_slots_per_cage=int(self._cfg.get("max_buoy_slots_per_cage", 16)),
            missing_sentinels=tuple(float(x) for x in self._cfg.get("missing_sentinels", (-999.0, -9999.0))),
        )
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
        window_epoch = end_utc // cfg.window_seconds
        outcome = self.wal.commit_shard(
            idempotency_key=idempotency_key,
            cage_id=cage_id,
            shard_id=shard_id,
            window_epoch=window_epoch,
            rule_version=rule.version,
            payload=merged_fold.to_payload(),
            fold_digest=merged_fold.fold_digest,
            expected_lock_rev=lock_rev,
        )
        return {
            "commit_id": outcome.record.commit_id,
            "deduplicated": outcome.deduplicated,
            "lock_rev": outcome.lock_rev,
            "rule_version": rule.version,
            "fence_epoch": rule.fence_epoch,
            "fold_digest": merged_fold.fold_digest,
            "active_count": merged_fold.active_count,
            "masked_count": merged_fold.masked_count,
            "future_rejected_count": batch.future_rejected_count,
            "padding_slot_count": batch.padding_slot_count,
            "global_do_mean": merged_fold.global_do_mean,
            "global_oxygen_flux": merged_fold.global_oxygen_flux,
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
        return {
            "rule_version": new_rule.version,
            "rule_digest": new_rule.rule_digest,
            "fence_epoch": new_rule.fence_epoch,
            "lock_rev": new_rev,
            "momentum_isolated": True,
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
        return {
            "rolled_back_to_version": rolled_rule.version,
            "rule_digest": rolled_rule.rule_digest,
            "fence_epoch": rolled_rule.fence_epoch,
            "lock_rev": new_rev,
            "stale_state_isolated": True,
        }

    def retract_shard(
        self,
        shard_id: str,
        expected_lock_rev: int | None = None,
    ) -> dict[str, Any]:
        """Retract a late/corrupted shard and recompute active cage fold summary."""
        lock_rev = self.wal.get_ledger_state().lock_rev if expected_lock_rev is None else int(expected_lock_rev)
        count, new_rev = self.wal.retract_shard(shard_id, expected_lock_rev=lock_rev)
        rebuilt = self._rebuild_active_fold()
        return {
            "shard_id": shard_id,
            "retracted_count": count,
            "lock_rev": new_rev,
            "remaining_active_count": rebuilt.active_count,
            "rebuilt_fold_digest": rebuilt.fold_digest,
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
