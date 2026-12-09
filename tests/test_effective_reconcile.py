"""Tests for effective-shard reconciliation: boundary scope, idempotent backfill,
concurrent retract/backfill invariants, downstream warning rebuild, persistence,
HTTP/CLI wiring, and the 1000-reading / 2 s / 4 MiB catch-up SLA."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
import unittest

from mariculture_do_mask.aquaculture_wal import (
    AquacultureWalStore,
    ShardEventResult,
)
from mariculture_do_mask.cli import run_cli
from mariculture_do_mask.coordinator import MariculturePipelineCoordinator
from mariculture_do_mask.effective_shard_reconcile import (
    CATCH_UP_ITEM_BUDGET,
    CATCH_UP_MEMORY_BUDGET_BYTES,
    CATCH_UP_TIME_BUDGET_SECONDS,
    EffectiveShardReconciler,
)
from mariculture_do_mask.http_api import ApiRouter


END_ISO = "2025-10-09T03:00:00Z"


def reading(cage_id, buoy_id, observed_at, do, *, salinity=33.5, current=0.45,
            weight=1.0, seq=1, **extra):
    payload = {
        "cage_id": cage_id,
        "buoy_id": buoy_id,
        "observed_at": observed_at,
        "seq_no": seq,
        "dissolved_oxygen": do,
        "salinity": salinity,
        "current_speed": current,
        "weight": weight,
    }
    payload.update(extra)
    return payload


def calm_baseline(cage="CAGE-01"):
    """Two low-DO readings whose flux matches the initial model baseline (no bloom)."""
    return [
        reading(cage, "B1", "2025-10-09T02:10:00Z", 0.65, seq=1),
        reading(cage, "B2", "2025-10-09T02:11:00Z", 0.65, seq=2),
    ]


def spike_reading(cage="CAGE-01"):
    """One extreme-current reading producing a decisive bloom spike."""
    return [reading(cage, "BS", "2025-10-09T02:20:00Z", 20.0, current=30.0, seq=9)]


def fold_payload(cage="CAGE-01", active=1, digest="d", rule_digest="ledger-digest"):
    """Minimal payload shaped like OxygenFoldResult.to_payload()."""
    return {
        "rule_version": 1,
        "rule_digest": rule_digest,
        "fence_epoch": 1,
        "fold_digest": digest,
        "accumulators": [
            {
                "cage_id": cage,
                "active_count": active,
                "masked_count": 0,
                "sum_weight_dec": str(float(active)),
                "sum_do_dec": str(6.0 * active),
                "sum_do_sq_dec": str(36.0 * active),
                "sum_sal_delta_dec": "0",
                "sum_cur_delta_dec": "0",
                "sum_flux_dec": str(6.0 * active),
            }
        ],
    }


class TestEffectiveShardLedgerStateMachine(unittest.TestCase):
    def setUp(self) -> None:
        self.store = AquacultureWalStore(":memory:")
        self.rule = self.store.get_active_rule()

    def tearDown(self) -> None:
        self.store.close()

    def _write(self, op="INGEST", key="k1", cage="CAGE-01", shard="SHARD-1",
               payload=None, rev=None):
        return self.store.apply_shard_event(
            operation=op,
            idempotency_key=key,
            cage_id=cage,
            shard_id=shard,
            window_epoch=100,
            rule_version=self.rule.version,
            payload=payload if payload is not None
            else fold_payload(cage, rule_digest=self.rule.rule_digest),
            fold_digest="dig-" + key,
            expected_lock_rev=rev,
        )

    def test_backfill_keeps_one_effective_contribution_and_retains_versions(self) -> None:
        first = self._write(key="k-ingest")
        self.assertTrue(first.applied and not first.deduplicated)
        self.assertEqual(first.revision, 1)

        backfill = self._write(op="BACKFILL", key="k-backfill", shard="SHARD-1")
        self.assertTrue(backfill.applied)
        self.assertEqual(backfill.revision, 2)
        self.assertEqual(backfill.superseded_count, 1)
        self.assertEqual(backfill.previous_head_commit_id, first.head_commit_id)

        versions = self.store.list_shard_versions("CAGE-01", "SHARD-1")
        self.assertEqual([(v.shard_revision, v.status) for v in versions],
                         [(1, "SUPERSEDED"), (2, "ACTIVE")])
        effective = self.store.list_effective_shards()
        shard_rows = [s for s in effective if s.shard_id == "SHARD-1"]
        self.assertEqual(len(shard_rows), 1)
        self.assertEqual(shard_rows[0].commit_id, backfill.head_commit_id)
        self.assertEqual(self.store.count_shard_versions(), 2)

    def test_retry_same_backfill_key_is_deduplicated_and_applies_once(self) -> None:
        first = self._write(op="BACKFILL", key="bf-same")
        retry = self._write(op="BACKFILL", key="bf-same")
        self.assertFalse(retry.applied)
        self.assertTrue(retry.deduplicated)
        self.assertEqual(retry.head_commit_id, first.head_commit_id)
        rows = self.store._conn.execute(
            "SELECT COUNT(*) c FROM shard_commits WHERE idempotency_key = 'bf-same'"
        ).fetchone()["c"]
        self.assertEqual(rows, 1)
        self.assertEqual(len(self.store.list_effective_shards()), 1)

    def test_retract_removes_current_head_and_second_retract_is_noop(self) -> None:
        self._write(key="k1")
        ret = self.store.apply_shard_event(
            operation="RETRACT", idempotency_key="", cage_id="CAGE-01",
            shard_id="SHARD-1", window_epoch=None, rule_version=None,
            payload=None, fold_digest="",
        )
        self.assertTrue(ret.applied)
        self.assertEqual(ret.retracted_count, 1)
        self.assertEqual(ret.scope, "CAGE")
        self.assertEqual(self.store.list_effective_shards(), ())

        again = self.store.apply_shard_event(
            operation="RETRACT", idempotency_key="", cage_id="CAGE-01",
            shard_id="SHARD-1", window_epoch=None, rule_version=None,
            payload=None, fold_digest="",
        )
        self.assertFalse(again.applied)
        self.assertEqual(again.retracted_count, 0)
        # The retracted history row is retained with its version.
        versions = self.store.list_shard_versions("CAGE-01", "SHARD-1")
        self.assertEqual(len(versions), 1)
        self.assertEqual(versions[0].status, "RETRACTED")

    def test_retract_then_backfill_reestablishes_single_head(self) -> None:
        self._write(key="k1")
        self.store.apply_shard_event(
            operation="RETRACT", idempotency_key="", cage_id="CAGE-01",
            shard_id="SHARD-1", window_epoch=None, rule_version=None,
            payload=None, fold_digest="",
        )
        bf = self._write(op="BACKFILL", key="k2")
        self.assertTrue(bf.applied)
        self.assertEqual(bf.revision, 2)
        effective = [s for s in self.store.list_effective_shards() if s.shard_id == "SHARD-1"]
        self.assertEqual(len(effective), 1)
        self.assertEqual(effective[0].commit_id, bf.head_commit_id)

    def test_caliber_snapshot_and_reconcile_audit_trail(self) -> None:
        self._write(key="k1", cage="CAGE-01")
        self._write(key="k2", cage="CAGE-02", shard="SHARD-2")
        snap = self.store.get_caliber_snapshot()
        revisions = dict(snap.cage_revisions)
        self.assertEqual(revisions["CAGE-01"], 1)
        self.assertEqual(revisions["CAGE-02"], 1)
        self.assertGreaterEqual(snap.region_revision, 3)  # seed + 2 events
        runs = self.store.list_reconcile_runs(limit=50)
        ops = [r.operation for r in runs]
        self.assertIn("INGEST", ops)
        self.assertTrue(all(r.scope in ("CAGE", "REGION") for r in runs))

    def test_legacy_commit_shard_rows_remain_visible_as_effective(self) -> None:
        outcome = self.store.commit_shard(
            idempotency_key="legacy-k", cage_id="CAGE-LEG", shard_id="SHARD-LEG",
            window_epoch=1, rule_version=self.rule.version,
            payload=fold_payload("CAGE-LEG", rule_digest=self.rule.rule_digest),
            fold_digest="legacy-d", expected_lock_rev=1,
        )
        self.assertFalse(outcome.deduplicated)
        reconciler = EffectiveShardReconciler(self.store)
        view, aligned, excluded = reconciler.load_region_fold(self.rule)
        self.assertEqual(aligned, 1)
        self.assertEqual(excluded, 0)
        self.assertEqual(view.active_count, 1)

    def test_concurrent_same_key_backfill_inserts_once(self) -> None:
        barrier = threading.Barrier(16)
        outcomes: list[ShardEventResult | None] = []
        errors: list[BaseException] = []

        def worker() -> None:
            barrier.wait()
            try:
                outcomes.append(self._write(op="BACKFILL", key="concurrent-bf"))
            except BaseException as exc:  # pragma: no cover - surfaced via assertion
                errors.append(exc)

        with ThreadPoolExecutor(max_workers=16) as pool:
            list(pool.map(lambda _: worker(), range(16)))
        self.assertEqual(errors, [])
        self.assertEqual(len(outcomes), 16)
        applied = [o for o in outcomes if o is not None and o.applied]
        dedup = [o for o in outcomes if o is not None and o.deduplicated]
        self.assertEqual(len(applied), 1)
        self.assertEqual(len(dedup), 15)
        count = self.store._conn.execute(
            "SELECT COUNT(*) c FROM shard_commits WHERE idempotency_key = 'concurrent-bf'"
        ).fetchone()["c"]
        self.assertEqual(count, 1)

    def test_concurrent_retract_and_distinct_backfills_never_double_count(self) -> None:
        self._write(key="init", cage="CAGE-RACE", shard="SHARD-RACE")
        barrier = threading.Barrier(24)
        errors: list[BaseException] = []

        def worker(i: int) -> None:
            barrier.wait()
            try:
                if i % 2 == 0:
                    self._write(
                        op="BACKFILL", key=f"race-bf-{i}", cage="CAGE-RACE",
                        shard="SHARD-RACE",
                        payload=fold_payload(
                            "CAGE-RACE", active=1, digest=f"d{i}",
                            rule_digest=self.rule.rule_digest,
                        ),
                    )
                else:
                    self.store.apply_shard_event(
                        operation="RETRACT", idempotency_key="", cage_id="CAGE-RACE",
                        shard_id="SHARD-RACE", window_epoch=None, rule_version=None,
                        payload=None, fold_digest="",
                    )
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        with ThreadPoolExecutor(max_workers=24) as pool:
            list(pool.map(worker, range(24)))
        self.assertEqual(errors, [])

        head = self.store._conn.execute(
            "SELECT h.status hs, sc.status cs, h.head_commit_id hc, sc.commit_id cc "
            "FROM shard_heads h JOIN shard_commits sc ON sc.commit_id = h.head_commit_id "
            "WHERE h.shard_key = ?",
            ("CAGE-RACE\x00SHARD-RACE",),
        ).fetchone()
        self.assertEqual(head["hc"], head["cc"])
        self.assertEqual(head["hs"], head["cs"])
        effective = [
            s for s in self.store.list_effective_shards() if s.shard_id == "SHARD-RACE"
        ]
        if head["hs"] == "ACTIVE":
            self.assertEqual(len(effective), 1)
            fold, aligned, _ = EffectiveShardReconciler(self.store).load_region_fold(self.rule)
            self.assertEqual(aligned, 1)
            self.assertEqual(fold.active_count, 1)
        else:
            self.assertEqual(len(effective), 0)
            fold, aligned, _ = EffectiveShardReconciler(self.store).load_region_fold(self.rule)
            self.assertEqual(aligned, 0)
            self.assertTrue(fold.empty_degraded)
        # Append-only history: initial ingest + 12 distinct backfill versions.
        self.assertEqual(self.store.count_shard_versions(), 13)


class TestEffectiveReconcilerBoundaryAndViews(unittest.TestCase):
    def setUp(self) -> None:
        self.store = AquacultureWalStore(":memory:")
        self.reconciler = EffectiveShardReconciler(self.store)
        self.rule = self.store.get_active_rule()

    def tearDown(self) -> None:
        self.store.close()

    def test_boundary_classification(self) -> None:
        scope, reason = self.reconciler.classify_boundary("BACKFILL", ("CAGE-01",))
        self.assertEqual(scope, "CAGE")
        self.assertIn("single_cage", reason)
        scope, _ = self.reconciler.classify_boundary("BACKFILL", ("CAGE-01", "CAGE-02"))
        self.assertEqual(scope, "REGION")
        scope, _ = self.reconciler.classify_boundary("RULE_VERSION", ("CAGE-01",), rule_changed=True)
        self.assertEqual(scope, "REGION")
        scope, _ = self.reconciler.classify_boundary("RECONCILE", ("CAGE-01",), force_region=True)
        self.assertEqual(scope, "REGION")

    def test_cage_fold_merges_slices_and_matches_region_cage(self) -> None:
        coord = MariculturePipelineCoordinator(":memory:")
        try:
            coord.ingest_shard(
                "k1", "CAGE-01", "SHARD-A", calm_baseline("CAGE-01"), END_ISO
            )
            coord.ingest_shard(
                "k2", "CAGE-01", "SHARD-B",
                [reading("CAGE-01", "B3", "2025-10-09T02:30:00Z", 7.0, seq=3)], END_ISO,
            )
            rule = coord.wal.get_active_rule()
            region_view, _ = coord.reconciler.build_region_view(rule)
            cage_view = coord.reconciler.build_cage_view("CAGE-01", rule, force=True)
            region_cage = next(c for c in region_view.cage_views if c.cage_id == "CAGE-01")
            self.assertEqual(cage_view.fold_digest, region_cage.fold_digest)
            self.assertEqual(cage_view.active_count, region_cage.active_count)
            self.assertEqual(cage_view.active_count, 3)
            # Exactly one warning assessment per cage (no duplicate slices).
            self.assertEqual(len(cage_view.warnings), 1)
        finally:
            coord.close()

    def test_cage_cache_served_without_rebuild_until_revision_changes(self) -> None:
        coord = MariculturePipelineCoordinator(":memory:")
        try:
            rule = coord.wal.get_active_rule()
            coord.ingest_shard("k-c2", "CAGE-02", "SHARD-C2",
                               calm_baseline("CAGE-02"), END_ISO)
            first = coord.reconciler.build_cage_view("CAGE-02", rule)
            second = coord.reconciler.build_cage_view("CAGE-02", rule)
            self.assertIs(first, second)  # revision token unchanged -> cached
            coord.ingest_shard("k-c1", "CAGE-01", "SHARD-C1",
                               calm_baseline("CAGE-01"), END_ISO)
            third = coord.reconciler.build_cage_view("CAGE-02", rule)
            self.assertIs(third, second)  # CAGE-02 revision untouched by CAGE-01 event
        finally:
            coord.close()

    def test_catch_up_benchmark_meets_two_seconds_and_four_mib(self) -> None:
        report = self.reconciler.run_catch_up_benchmark(items=CATCH_UP_ITEM_BUDGET)
        self.assertEqual(report.items, 1000)
        self.assertLessEqual(report.elapsed_seconds, CATCH_UP_TIME_BUDGET_SECONDS)
        self.assertLessEqual(report.peak_memory_bytes, CATCH_UP_MEMORY_BUDGET_BYTES)
        self.assertTrue(report.within_time_budget)
        self.assertTrue(report.within_memory_budget)
        self.assertTrue(report.passed)
        self.assertGreater(report.active_count, 0)


class TestCoordinatorEffectiveCaliberFlow(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = MariculturePipelineCoordinator(":memory:")

    def tearDown(self) -> None:
        self.coord.close()

    def test_retract_spike_clears_bloom_warning_and_restores_weights(self) -> None:
        self.coord.ingest_shard(
            "base", "CAGE-01", "SHARD-BASE", calm_baseline(), END_ISO
        )
        spike_res = self.coord.ingest_shard(
            "spike", "CAGE-01", "SHARD-SPIKE", spike_reading(), END_ISO
        )
        self.assertEqual(spike_res["boundary"]["scope"], "CAGE")
        hot = self.coord.get_effective_state("CAGE-01")
        self.assertTrue(hot["bloom"]["warnings"][0]["flagged_anomalous"])
        self.assertGreater(hot["fold"]["global_oxygen_flux"], 20.0)

        ret = self.coord.retract_shard("SHARD-SPIKE", cage_id="CAGE-01")
        self.assertEqual(ret["retracted_count"], 1)
        self.assertEqual(ret["scope"], "CAGE")
        self.assertEqual(ret["remaining_active_count"], 2)
        cool = self.coord.get_effective_state("CAGE-01")
        self.assertFalse(cool["bloom"]["warnings"][0]["flagged_anomalous"])
        self.assertAlmostEqual(cool["fold"]["global_oxygen_flux"], 0.65, places=9)
        self.assertEqual(cool["fold"]["active_count"], 2)
        # The retract response itself carries the refreshed warning block.
        self.assertFalse(ret["effective"]["bloom"]["warnings"][0]["flagged_anomalous"])

    def test_single_cage_event_keeps_other_cage_available_at_same_revision(self) -> None:
        self.coord.ingest_shard("c2", "CAGE-02", "SHARD-C2", calm_baseline("CAGE-02"), END_ISO)
        before = self.coord.get_effective_state("CAGE-02")
        rev_before = before["cage"]["cage_revision"]
        digest_before = before["fold"]["fold_digest"]

        self.coord.ingest_shard("c1-base", "CAGE-01", "SHARD-C1", calm_baseline("CAGE-01"), END_ISO)
        self.coord.ingest_shard("c1-spike", "CAGE-01", "SHARD-S1", spike_reading("CAGE-01"), END_ISO)
        self.coord.retract_shard("SHARD-S1", cage_id="CAGE-01")

        after = self.coord.get_effective_state("CAGE-02")
        self.assertTrue(after["cage"]["available"])
        self.assertEqual(after["cage"]["cage_revision"], rev_before)
        self.assertEqual(after["fold"]["fold_digest"], digest_before)
        self.assertEqual(after["fold"]["active_count"], 2)

    def test_backfill_idempotent_and_corrects_effective_weights_once(self) -> None:
        self.coord.ingest_shard(
            "orig", "CAGE-01", "SHARD-FIX", calm_baseline(), END_ISO
        )
        corrected = [
            reading("CAGE-01", "B1", "2025-10-09T02:10:00Z", 7.0, seq=1),
            reading("CAGE-01", "B2", "2025-10-09T02:11:00Z", 7.2, seq=2),
        ]
        first = self.coord.backfill_shard("fix-key", "CAGE-01", "SHARD-FIX", corrected, END_ISO)
        self.assertTrue(first["applied"])
        self.assertFalse(first["deduplicated"])
        self.assertEqual(first["shard_revision"], 2)
        self.assertEqual(first["superseded_count"], 1)

        retry = self.coord.backfill_shard("fix-key", "CAGE-01", "SHARD-FIX", corrected, END_ISO)
        self.assertTrue(retry["deduplicated"])
        self.assertEqual(retry["commit_id"], first["commit_id"])

        state = self.coord.get_effective_state("CAGE-01")
        self.assertEqual(state["fold"]["active_count"], 2)
        self.assertAlmostEqual(state["fold"]["global_do_mean"], 7.1, places=9)
        versions = self.coord.wal.list_shard_versions("CAGE-01", "SHARD-FIX")
        self.assertEqual([v.status for v in versions], ["SUPERSEDED", "ACTIVE"])

    def test_rule_version_change_fences_whole_region(self) -> None:
        self.coord.ingest_shard("k1", "CAGE-01", "SHARD-R", calm_baseline(), END_ISO)
        up = self.coord.update_calibration({"learning_rate": 0.2})
        self.assertEqual(up["scope"], "REGION")
        self.assertGreaterEqual(up["region_revision"], 2)
        region = self.coord.get_effective_state()
        self.assertEqual(region["scope"], "REGION")
        self.assertEqual(region["caliber_excluded_shard_count"], 1)
        self.assertEqual(region["effective_shard_count"], 0)
        # get_state exposes the versioned audit trail and caliber block.
        state = self.coord.get_state()
        self.assertIn("effective_caliber", state)
        ops = [run["operation"] for run in state["reconcile_runs"]]
        self.assertIn("RULE_VERSION", ops)

    def test_reconcile_run_records_boundary(self) -> None:
        self.coord.ingest_shard("k1", "CAGE-01", "SHARD-R", calm_baseline(), END_ISO)
        report = self.coord.reconcile_effective(cage_id="CAGE-01")
        self.assertEqual(report["scope"], "CAGE")
        runs = self.coord.wal.list_reconcile_runs(limit=50)
        self.assertTrue(any(r.operation == "RECONCILE" and r.scope == "CAGE" for r in runs))

    def test_concurrent_coordinator_retract_backfill_invariants(self) -> None:
        self.coord.ingest_shard(
            "init", "CAGE-RACE", "SHARD-R",
            [reading("CAGE-RACE", "B1", "2025-10-09T02:00:00Z", 6.0, seq=1)], END_ISO,
        )
        barrier = threading.Barrier(16)
        errors: list[BaseException] = []

        def worker(i: int) -> None:
            barrier.wait()
            try:
                if i % 2 == 0:
                    self.coord.backfill_shard(
                        f"coord-bf-{i}", "CAGE-RACE", "SHARD-R",
                        [reading("CAGE-RACE", f"B{i}", "2025-10-09T02:00:00Z",
                                  6.0 + i * 0.01, seq=i + 1)],
                        END_ISO,
                    )
                else:
                    self.coord.retract_shard("SHARD-R", cage_id="CAGE-RACE")
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        with ThreadPoolExecutor(max_workers=16) as pool:
            list(pool.map(worker, range(16)))
        self.assertEqual(errors, [])

        report = self.coord.reconcile_effective()
        region = report["effective"]
        race_effective = [
            s for s in self.coord.wal.list_effective_shards() if s.shard_id == "SHARD-R"
        ]
        head = self.coord.wal._conn.execute(
            "SELECT status FROM shard_heads WHERE shard_key = ?",
            ("CAGE-RACE\x00SHARD-R",),
        ).fetchone()
        if head["status"] == "ACTIVE":
            self.assertEqual(len(race_effective), 1)
            self.assertEqual(region["fold"]["active_count"], 1)
        else:
            self.assertEqual(len(race_effective), 0)
            self.assertEqual(region["fold"]["active_count"], 0)

    def test_ledger_versions_survive_reopen_on_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "effective.sqlite3")
            first = MariculturePipelineCoordinator(db_path)
            first.backfill_shard(
                "persist-bf", "CAGE-07", "SHARD-P",
                [reading("CAGE-07", "B1", "2025-10-09T02:00:00Z", 6.1)], END_ISO,
            )
            first.retract_shard("SHARD-P", cage_id="CAGE-07")
            first.close()

            second = MariculturePipelineCoordinator(db_path)
            try:
                versions = second.wal.list_shard_versions("CAGE-07", "SHARD-P")
                self.assertEqual([v.status for v in versions], ["RETRACTED"])
                view = second.get_effective_state("CAGE-07")
                self.assertEqual(view["cage"]["active_count"], 0)
                self.assertTrue(view["cage"]["available"])
                runs = second.wal.list_reconcile_runs(limit=100)
                self.assertIn("RETRACT", [r.operation for r in runs])
            finally:
                second.close()


class TestEffectiveReconcileHttpAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = MariculturePipelineCoordinator(":memory:")
        self.router = ApiRouter(self.coord)

    def tearDown(self) -> None:
        self.coord.close()

    def _post(self, path, payload):
        body = json.dumps(payload).encode("utf-8")
        return self.router.dispatch("POST", path, body)

    def test_routes_list_includes_new_endpoints(self) -> None:
        status, body = self.router.dispatch("GET", "/routes")
        self.assertEqual(status, 200)
        paths = {r["path"] for r in body["routes"]}
        self.assertIn("/api/v1/cages/backfill", paths)
        self.assertIn("/api/v1/cages/effective", paths)
        self.assertIn("/api/v1/reconcile/run", paths)
        self.assertIn("/api/v1/reconcile/catch-up", paths)
        self.assertIn("/api/v1/ledger/history", paths)

    def test_backfill_effective_get_reconcile_and_catchup_routes(self) -> None:
        status, body = self._post("/api/v1/cages/backfill", {
            "idempotency_key": "http-bf",
            "cage_id": "CAGE-01",
            "shard_id": "SHARD-H",
            "window_end_utc": END_ISO,
            "readings": calm_baseline(),
        })
        self.assertEqual(status, 200, body)
        self.assertFalse(body["deduplicated"])
        self.assertIn(body["boundary"]["scope"], ("CAGE", "REGION"))
        self.assertIn("effective", body)

        status, body = self.router.dispatch(
            "GET", "/api/v1/cages/effective?cage_id=CAGE-01"
        )
        self.assertEqual(status, 200, body)
        self.assertEqual(body["cage_id"], "CAGE-01")
        self.assertEqual(body["cage"]["active_count"], 2)

        status, body = self._post("/api/v1/reconcile/run", {"cage_id": "CAGE-01"})
        self.assertEqual(status, 200, body)
        self.assertTrue(body["reconciled"])

        status, body = self._post("/api/v1/reconcile/catch-up", {"items": 300})
        self.assertEqual(status, 200, body)
        self.assertTrue(body["passed"])
        self.assertLessEqual(body["elapsed_seconds"], CATCH_UP_TIME_BUDGET_SECONDS)
        self.assertLessEqual(body["peak_memory_bytes"], CATCH_UP_MEMORY_BUDGET_BYTES)

    def test_cli_catch_up_command_reports_pass(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = run_cli(["catch-up", "--items", "300"])
        self.assertEqual(code, 0)
        report = json.loads(buf.getvalue())
        self.assertTrue(report["passed"])
        self.assertEqual(report["items"], 300)

    def test_ledger_history_exposes_versions_and_audit_runs(self) -> None:
        self.coord.backfill_shard(
            "hist-bf", "CAGE-01", "SHARD-HIST", calm_baseline(), END_ISO
        )
        self.coord.retract_shard("SHARD-HIST", cage_id="CAGE-01")
        history = self.coord.ledger_history(cage_id="CAGE-01", shard_id="SHARD-HIST")
        statuses = [v["status"] for v in history["shard_versions"]]
        self.assertEqual(statuses, ["RETRACTED"])
        ops = [r["operation"] for r in history["reconcile_runs"]]
        self.assertIn("BACKFILL", ops)
        self.assertIn("RETRACT", ops)
        self.assertGreaterEqual(history["caliber"]["region_revision"], 2)

        status, body = self.router.dispatch(
            "GET",
            "/api/v1/ledger/history?cage_id=CAGE-01&shard_id=SHARD-HIST&limit=50",
        )
        self.assertEqual(status, 200, body)
        self.assertEqual([v["status"] for v in body["shard_versions"]], ["RETRACTED"])
        self.assertTrue(any(r["operation"] == "RETRACT" for r in body["reconcile_runs"]))


if __name__ == "__main__":
    unittest.main()
