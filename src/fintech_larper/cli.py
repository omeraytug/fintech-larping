"""Command-line entry point: `fintech-larper <command>`."""

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

from fintech_larper.config import EVAL_END, HISTORY_START, SYMBOLS


def _date(value: str) -> date:
    return date.fromisoformat(value)


def cmd_db_init(args: argparse.Namespace) -> int:
    from fintech_larper.data.db import get_engine, init_db

    init_db(get_engine())
    print("Database schema initialised.")
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    from fintech_larper.data.db import get_engine
    from fintech_larper.data.ingest import IngestionValidationError, ingest

    try:
        result = ingest(get_engine(), args.tickers, args.start, args.end)
    except IngestionValidationError as exc:
        print(exc, file=sys.stderr)
        return 1
    for report in result.reports:
        print(report.summary())
    print(f"Run {result.run_id}: upserted {result.rows_upserted} rows.")
    return 0


def cmd_snapshot(args: argparse.Namespace) -> int:
    from fintech_larper.data.db import get_engine
    from fintech_larper.data.snapshot import export_snapshot

    info = export_snapshot(get_engine(), args.out_dir, args.start, args.end)
    print(f"Wrote {info.rows} rows to {info.path}")
    print(f"sha256: {info.sha256}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fintech-larper")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("db-init", help="create tables and seed tickers")
    p.set_defaults(func=cmd_db_init)

    p = sub.add_parser("ingest", help="fetch, validate, and store daily bars")
    p.add_argument("--tickers", nargs="+", default=list(SYMBOLS))
    p.add_argument("--start", type=_date, default=HISTORY_START)
    p.add_argument(
        "--end",
        type=_date,
        default=date.today(),
        help="exclusive; defaults to today so a partial session is never stored",
    )
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("snapshot", help="export a frozen Parquet snapshot")
    p.add_argument("--out-dir", type=Path, default=Path("data/snapshots"))
    p.add_argument("--start", type=_date, default=HISTORY_START)
    p.add_argument("--end", type=_date, default=EVAL_END, help="inclusive")
    p.set_defaults(func=cmd_snapshot)

    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
