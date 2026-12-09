"""Unit tests for SQLite WAL ledger, optimistic locking, idempotency, and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from mariculture_do_mask.aquaculture_wal import (
    AquacultureWalStore,
    CalibrationVersionError,
    OptimisticLockConflictError,
)


class TestAquacultureWal(unittest.TestCase):
    def test_wal_journal_mode_enabled_on_disk_db(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "ledger.sqlite3"
            store = AquacultureWalStore(str(db_path))
            try:
                state = store.get_ledger_state()
                self.assertEqual(state.journal_mode, "wal")
                self.assertEqual(state.active_rule.version, 1)
                self.assertEqual(state.lock_rev, 1)
            finally:
                store.close()

    def test_idempotent_shard_commit_deduplicates_replay(self) -> None:
        store = AquacultureWalStore(":memory:")
        try:
            rule = store.get_active_rule()
            first = store.commit_shard(
                idempotency_key="idem-cage1-001",
                cage_id="CAGE-01",
                shard_id="SHARD-1",
                window_epoch=488888,
                rule_version=rule.version,
                payload={"accumulators": []},
                fold_digest="dig-abc",
                expected_lock_rev=1,
            )
            replay = store.commit_shard(
                idempotency_key="idem-cage1-001",
                cage_id="CAGE-01",
                shard_id="SHARD-1",
                window_epoch=488888,
                rule_version=rule.version,
                payload={"accumulators": []},
                fold_digest="dig-abc",
                expected_lock_rev=1,
            )
            self.assertFalse(first.deduplicated)
            self.assertTrue(replay.deduplicated)
            self.assertEqual(first.record.commit_id, replay.record.commit_id)
            self.assertEqual(len(store.get_ledger_state().active_shards), 1)
        finally:
            store.close()

    def test_optimistic_lock_conflict_rejects_stale_writer(self) -> None:
        store = AquacultureWalStore(":memory:")
        try:
            _, rev2 = store.register_rule_version({"learning_rate": 0.15}, expected_lock_rev=1)
            self.assertEqual(rev2, 2)
            with self.assertRaises(OptimisticLockConflictError):
                store.register_rule_version({"learning_rate": 0.25}, expected_lock_rev=1)
        finally:
            store.close()

    def test_late_shard_retraction_moves_shard_out_of_active_pool(self) -> None:
        store = AquacultureWalStore(":memory:")
        try:
            res = store.commit_shard(
                idempotency_key="k-late",
                cage_id="CAGE-02",
                shard_id="SHARD-LATE",
                window_epoch=10,
                rule_version=1,
                payload={"accumulators": []},
                fold_digest="dig-late",
                expected_lock_rev=1,
            )
            count, rev3 = store.retract_shard("SHARD-LATE", expected_lock_rev=res.lock_rev)
            self.assertEqual(count, 1)
            self.assertEqual(rev3, 3)
            state = store.get_ledger_state()
            self.assertEqual(len(state.active_shards), 0)
            self.assertEqual(len(state.retracted_shards), 1)
        finally:
            store.close()

    def test_version_rollback_deactivates_superseded_checkpoints(self) -> None:
        store = AquacultureWalStore(":memory:")
        try:
            r2, rev2 = store.register_rule_version({"learning_rate": 0.22}, expected_lock_rev=1)
            ckpt = store.save_checkpoint(
                rule_version=r2.version,
                rule_digest=r2.rule_digest,
                fence_epoch=r2.fence_epoch,
                respiration_rate=0.55,
                salinity_coef=0.1,
                current_coef=0.2,
                momentum={"mom_resp": 0.4},
                expected_lock_rev=rev2,
            )
            self.assertTrue(ckpt.active)
            rolled, rev4 = store.rollback_to_version(1, expected_lock_rev=ckpt.lock_rev)
            self.assertEqual(rolled.version, 1)
            self.assertGreater(rolled.fence_epoch, r2.fence_epoch)
            state = store.get_ledger_state()
            self.assertIsNone(state.latest_checkpoint)
            self.assertEqual(state.lock_rev, rev4)
        finally:
            store.close()

    def test_stale_rule_version_shard_commit_rejected(self) -> None:
        store = AquacultureWalStore(":memory:")
        try:
            _, rev2 = store.register_rule_version({"learning_rate": 0.11}, expected_lock_rev=1)
            with self.assertRaises(CalibrationVersionError):
                store.commit_shard(
                    idempotency_key="k-stale-ver",
                    cage_id="CAGE-01",
                    shard_id="S1",
                    window_epoch=1,
                    rule_version=1,
                    payload={},
                    fold_digest="d",
                    expected_lock_rev=rev2,
                )
        finally:
            store.close()
