"""Command-line entrypoint supporting demo, bench, fault-replay, and serve."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
import sys
from typing import Sequence

from mariculture_do_mask.coordinator import MariculturePipelineCoordinator
from mariculture_do_mask.http_api import create_http_server
from mariculture_do_mask.salinity_parity_check.service import SalinityParityCheckService


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI subcommands for mariculture-do-mask."""
    parser = argparse.ArgumentParser(
        prog="mariculture-do-mask",
        description="Offshore mariculture DO multi-buoy fusion and zero-weight masking CLI",
    )
    parser.add_argument(
        "--db-path",
        default=os.environ.get("MARICULTURE_DB_PATH", ":memory:"),
        help="SQLite WAL path (default: :memory: or MARICULTURE_DB_PATH)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run end-to-end buoy fusion, replay, and rollback walkthrough")

    bench_p = sub.add_parser("bench", help="Measure throughput and tracemalloc linear memory budget")
    bench_p.add_argument("--items", type=int, default=1200, help="Number of buoy readings to process")
    bench_p.add_argument("--batch-size", type=int, default=8, help="Micro-batch size for streaming fold")

    sub.add_parser("fault-replay", help="Run numerical, masking, timezone, and WAL rollback fault checks")

    catchup_p = sub.add_parser(
        "catch-up",
        help="Stream 1000 readings through effective-shard catch-up and check the 2 s / 4 MiB SLA",
    )
    catchup_p.add_argument("--items", type=int, default=1000, help="Number of readings to catch up (default: 1000)")
    catchup_p.add_argument("--batch-size", type=int, default=16, help="Micro-batch size for streaming fold")

    serve_p = sub.add_parser("serve", help="Start ThreadingHTTPServer REST diagnostic service")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host address")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")

    return parser


def run_cli(argv: Sequence[str] | None = None) -> int:
    """Execute one CLI subcommand and emit JSON diagnostics to stdout."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        coord = MariculturePipelineCoordinator(db_path=args.db_path)
        try:
            result = coord.run_demo()
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0 if result["parity_matched"] else 1
        finally:
            coord.close()

    if args.command == "bench":
        probe = SalinityParityCheckService()
        report = probe.run_linear_memory_bench(
            items=max(50, int(args.items)),
            micro_batch_size=max(1, int(args.batch_size)),
        )
        print(json.dumps(asdict(report), indent=2, ensure_ascii=False))
        return 0

    if args.command == "fault-replay":
        probe = SalinityParityCheckService()
        report = probe.run_fault_replay()
        print(json.dumps(asdict(report), indent=2, ensure_ascii=False))
        return 0 if report.passed else 1

    if args.command == "catch-up":
        from mariculture_do_mask.aquaculture_wal.service import AquacultureWalStore
        from mariculture_do_mask.effective_shard_reconcile import EffectiveShardReconciler

        wal = AquacultureWalStore(":memory:")
        try:
            reconciler = EffectiveShardReconciler(wal)
            report = reconciler.run_catch_up_benchmark(
                items=max(1, int(args.items)),
                micro_batch_size=max(1, int(args.batch_size)),
            )
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
            return 0 if report.passed else 1
        finally:
            wal.close()

    if args.command == "serve":
        db_target = args.db_path
        if db_target != ":memory:":
            parent_dir = os.path.dirname(os.path.abspath(db_target))
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)
        coord = MariculturePipelineCoordinator(db_path=db_target)
        server = create_http_server(args.host, int(args.port), coord)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            coord.close()
        return 0

    parser.print_help(sys.stderr)
    return 2


def main() -> None:
    """Console script entrypoint."""
    raise SystemExit(run_cli())


if __name__ == "__main__":
    main()
