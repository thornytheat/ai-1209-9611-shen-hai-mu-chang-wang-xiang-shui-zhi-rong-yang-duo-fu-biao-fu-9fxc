"""Integration tests for coordinator, CLI commands, and ThreadingHTTPServer API."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.request

from mariculture_do_mask.cli import run_cli
from mariculture_do_mask.coordinator import MariculturePipelineCoordinator
from mariculture_do_mask.http_api import ApiRouter, create_http_server


class TestCliAndHttpApi(unittest.TestCase):
    def test_cli_demo_bench_and_fault_replay_exit_zero(self) -> None:
        for argv in (["demo"], ["bench", "--items", "120"], ["fault-replay"]):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = run_cli(argv)
            self.assertEqual(code, 0)
            parsed = json.loads(buf.getvalue())
            self.assertIsInstance(parsed, dict)

    def test_router_healthz_routes_and_404(self) -> None:
        coord = MariculturePipelineCoordinator(":memory:")
        try:
            router = ApiRouter(coord)
            st_h, body_h = router.dispatch("GET", "/healthz")
            self.assertEqual(st_h, 200)
            self.assertEqual(body_h["status"], "ok")

            st_r, body_r = router.dispatch("GET", "/routes")
            self.assertEqual(st_r, 200)
            self.assertGreaterEqual(len(body_r["routes"]), 5)

            st_404, body_404 = router.dispatch("GET", "/unknown/path")
            self.assertEqual(st_404, 404)
            self.assertIn("error", body_404)
        finally:
            coord.close()

    def test_router_ingest_step_retract_and_rollback_flow(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            coord = MariculturePipelineCoordinator(str(Path(tmpdir) / "api.sqlite3"))
            try:
                router = ApiRouter(coord)
                ingest_req = json.dumps(
                    {
                        "idempotency_key": "http-k1",
                        "cage_id": "CAGE-01",
                        "shard_id": "SHARD-H1",
                        "window_end_utc": "2025-10-09T03:00:00Z",
                        "readings": [
                            {
                                "cage_id": "CAGE-01",
                                "buoy_id": "B1",
                                "observed_at": "2025-10-09T02:10:00Z",
                                "seq_no": 1,
                                "dissolved_oxygen": 6.4,
                                "salinity": 33.4,
                                "current_speed": 0.45,
                                "weight": 1.2,
                            },
                            {
                                "cage_id": "CAGE-01",
                                "buoy_id": "PAD",
                                "observed_at": "2025-10-09T02:10:00Z",
                                "seq_no": 2,
                                "dissolved_oxygen": 999.0,
                                "salinity": 99.0,
                                "current_speed": 9.0,
                                "weight": 0.0,
                                "moored": False,
                            },
                        ],
                    }
                ).encode("utf-8")
                st_in, body_in = router.dispatch("POST", "/api/v1/cages/ingest", ingest_req)
                self.assertEqual(st_in, 200)
                self.assertEqual(body_in["active_count"], 1)

                st_step, body_step = router.dispatch("POST", "/api/v1/cages/step", json.dumps({"target_do_flux": 6.0}).encode("utf-8"))
                self.assertEqual(st_step, 200)
                self.assertEqual(body_step["active_count"], 1)

                st_ret, body_ret = router.dispatch("POST", "/api/v1/cages/retract", json.dumps({"shard_id": "SHARD-H1"}).encode("utf-8"))
                self.assertEqual(st_ret, 200)
                self.assertEqual(body_ret["retracted_count"], 1)
                self.assertEqual(body_ret["remaining_active_count"], 0)

                st_rb, body_rb = router.dispatch("POST", "/api/v1/calibration/rollback", json.dumps({"target_version": 1}).encode("utf-8"))
                self.assertEqual(st_rb, 200)
                self.assertEqual(body_rb["rolled_back_to_version"], 1)
            finally:
                coord.close()

    def test_router_optimistic_lock_conflict_returns_409(self) -> None:
        coord = MariculturePipelineCoordinator(":memory:")
        try:
            router = ApiRouter(coord)
            bad_req = json.dumps({"target_version": 1, "expected_lock_rev": 999}).encode("utf-8")
            st, body = router.dispatch("POST", "/api/v1/calibration/rollback", bad_req)
            self.assertEqual(st, 409)
            self.assertEqual(body["code"], "optimistic_lock_conflict")
        finally:
            coord.close()

    def test_router_invalid_json_returns_400(self) -> None:
        coord = MariculturePipelineCoordinator(":memory:")
        try:
            router = ApiRouter(coord)
            st, body = router.dispatch("POST", "/api/v1/cages/step", b"{invalid-json")
            self.assertEqual(st, 400)
            self.assertIn("error", body)
        finally:
            coord.close()

    def test_ephemeral_port_http_server_smoke(self) -> None:
        coord = MariculturePipelineCoordinator(":memory:")
        server = create_http_server("127.0.0.1", 0, coord)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=1.0)
            coord.close()
