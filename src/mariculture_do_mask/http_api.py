"""Standard-library ThreadingHTTPServer JSON API for mariculture DO fusion."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from typing import Any
from urllib.parse import parse_qs, urlparse

from mariculture_do_mask.aquaculture_wal.contracts import (
    CalibrationVersionError,
    OptimisticLockConflictError,
    ShardLedgerError,
)
from mariculture_do_mask.buoy_probe_intake.contracts import IntakeValidationError
from mariculture_do_mask.coordinator import MariculturePipelineCoordinator

ROUTE_TABLE = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and WAL status probe"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API routes"},
    {"method": "GET", "path": "/api/v1/cages/state", "summary": "Active rule, shards, model state, and effective caliber"},
    {"method": "GET", "path": "/api/v1/cages/effective", "summary": "Effective-shard fold and bloom warnings for one cage or the region"},
    {"method": "GET", "path": "/api/v1/ledger/history", "summary": "Append-only shard version chains and reconciliation audit runs"},
    {"method": "POST", "path": "/api/v1/cages/ingest", "summary": "Ingest and fold one buoy shard"},
    {"method": "POST", "path": "/api/v1/cages/backfill", "summary": "Backfill a late shard version with exactly one effective contribution"},
    {"method": "POST", "path": "/api/v1/cages/step", "summary": "Run algal gate and respiration step"},
    {"method": "POST", "path": "/api/v1/calibration/rollback", "summary": "Roll back calibration version"},
    {"method": "POST", "path": "/api/v1/cages/retract", "summary": "Retract late shard from ledger and rebuild effective caliber"},
    {"method": "POST", "path": "/api/v1/reconcile/run", "summary": "Replay effective shards and determine the effective boundary"},
    {"method": "POST", "path": "/api/v1/reconcile/catch-up", "summary": "Run the 1000-reading 2 s / 4 MiB catch-up probe"},
)


class ApiRouter:
    """Thread-safe JSON request dispatcher decoupled from socket transport."""

    def __init__(self, coordinator: MariculturePipelineCoordinator) -> None:
        self._coord = coordinator
        self._lock = threading.Lock()

    def dispatch(self, method: str, raw_path: str, body_bytes: bytes = b"") -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP method/path/body tuple and return (status_code, json_dict)."""
        parsed_url = urlparse(raw_path)
        path = parsed_url.path
        query = parse_qs(parsed_url.query)
        verb = method.upper()

        if verb == "GET" and path == "/healthz":
            with self._lock:
                state = self._coord.get_state()
            return HTTPStatus.OK, {
                "status": "ok",
                "service": "mariculture-do-mask",
                "journal_mode": state["journal_mode"],
                "rule_version": state["active_rule"]["version"],
                "lock_rev": state["lock_rev"],
                "region_revision": state["effective_caliber"].get("region_revision"),
            }

        if verb == "GET" and path == "/routes":
            return HTTPStatus.OK, {"routes": list(ROUTE_TABLE)}

        if verb == "GET" and path == "/api/v1/cages/state":
            with self._lock:
                return HTTPStatus.OK, self._coord.get_state()

        if verb == "GET" and path == "/api/v1/cages/effective":
            cage_id = (query.get("cage_id") or [None])[0]
            with self._lock:
                return HTTPStatus.OK, self._coord.get_effective_state(cage_id=cage_id)

        if verb == "GET" and path == "/api/v1/ledger/history":
            cage_id = (query.get("cage_id") or [None])[0]
            shard_id = (query.get("shard_id") or [None])[0]
            limit_raw = (query.get("limit") or ["100"])[0]
            try:
                limit = int(limit_raw)
            except (TypeError, ValueError):
                limit = 100
            with self._lock:
                return HTTPStatus.OK, self._coord.ledger_history(
                    cage_id=cage_id, shard_id=shard_id, limit=limit
                )

        if verb != "POST":
            return HTTPStatus.NOT_FOUND, {"error": "route not found", "method": verb, "path": path}

        try:
            payload = json.loads(body_bytes.decode("utf-8")) if body_bytes.strip() else {}
            if not isinstance(payload, dict):
                return HTTPStatus.BAD_REQUEST, {"error": "request body must be a JSON object"}
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": f"invalid JSON payload: {exc}"}

        try:
            with self._lock:
                if path == "/api/v1/cages/ingest":
                    result = self._coord.ingest_shard(
                        idempotency_key=str(payload["idempotency_key"]),
                        cage_id=str(payload["cage_id"]),
                        shard_id=str(payload["shard_id"]),
                        raw_readings=payload.get("readings", []),
                        window_end_utc=payload["window_end_utc"],
                        expected_lock_rev=payload.get("expected_lock_rev"),
                        micro_batch_size=int(payload.get("micro_batch_size", 4)),
                    )
                    return HTTPStatus.OK, result

                if path == "/api/v1/cages/backfill":
                    result = self._coord.backfill_shard(
                        idempotency_key=str(payload["idempotency_key"]),
                        cage_id=str(payload["cage_id"]),
                        shard_id=str(payload["shard_id"]),
                        raw_readings=payload.get("readings", []),
                        window_end_utc=payload["window_end_utc"],
                        expected_lock_rev=payload.get("expected_lock_rev"),
                        micro_batch_size=int(payload.get("micro_batch_size", 4)),
                    )
                    return HTTPStatus.OK, result

                if path == "/api/v1/cages/step":
                    result = self._coord.train_step(
                        target_do_flux=payload.get("target_do_flux"),
                        expected_lock_rev=payload.get("expected_lock_rev"),
                    )
                    return HTTPStatus.OK, result

                if path == "/api/v1/calibration/rollback":
                    result = self._coord.rollback_calibration(
                        target_version=int(payload["target_version"]),
                        expected_lock_rev=payload.get("expected_lock_rev"),
                    )
                    return HTTPStatus.OK, result

                if path == "/api/v1/cages/retract":
                    result = self._coord.retract_shard(
                        shard_id=str(payload["shard_id"]),
                        expected_lock_rev=payload.get("expected_lock_rev"),
                        cage_id=payload.get("cage_id"),
                    )
                    return HTTPStatus.OK, result

                if path == "/api/v1/reconcile/run":
                    result = self._coord.reconcile_effective(
                        cage_id=payload.get("cage_id"),
                    )
                    return HTTPStatus.OK, result

                if path == "/api/v1/reconcile/catch-up":
                    report = self._coord.reconciler.run_catch_up_benchmark(
                        items=int(payload.get("items", 1000)),
                        micro_batch_size=int(payload.get("micro_batch_size", 16)),
                    )
                    return HTTPStatus.OK, report.to_dict()
        except OptimisticLockConflictError as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc), "code": "optimistic_lock_conflict"}
        except CalibrationVersionError as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc), "code": "calibration_version_conflict"}
        except (KeyError, TypeError, ValueError, IntakeValidationError, ShardLedgerError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc)}

        return HTTPStatus.NOT_FOUND, {"error": "route not found", "method": verb, "path": path}


def make_handler_class(router: ApiRouter) -> type[BaseHTTPRequestHandler]:
    """Create a BaseHTTPRequestHandler bound to a shared ApiRouter."""

    class MaricultureRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            status, data = router.dispatch("GET", self.path)
            self._send_json(status, data)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b""
            status, data = router.dispatch("POST", self.path, body)
            self._send_json(status, data)

        def log_message(self, format: str, *args: object) -> None:
            return

    return MaricultureRequestHandler


def create_http_server(
    host: str,
    port: int,
    coordinator: MariculturePipelineCoordinator,
) -> ThreadingHTTPServer:
    """Instantiate a ThreadingHTTPServer bound to the given host and port."""
    router = ApiRouter(coordinator)
    handler_cls = make_handler_class(router)
    return ThreadingHTTPServer((host, port), handler_cls)
