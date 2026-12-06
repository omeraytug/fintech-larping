"""Command-line entry point: `fintech-larper <command>`."""

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

from fintech_larper.config import (
    EVAL_END,
    HISTORY_START,
    INPUT_COLUMNS,
    SNAPSHOT_PATH,
    SNAPSHOT_SHA256,
    SYMBOLS,
)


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


def cmd_backtest(args: argparse.Namespace) -> int:
    from fintech_larper.data.db import get_engine, init_db
    from fintech_larper.data.snapshot import content_hash, load_snapshot
    from fintech_larper.evaluation.runner import run_backtest
    from fintech_larper.models import MODELS

    # The frozen V1 snapshot is verified against its recorded hash; any other
    # snapshot file is accepted and its own hash is recorded with the run.
    expected = SNAPSHOT_SHA256 if args.snapshot == SNAPSHOT_PATH else None
    bars = load_snapshot(args.snapshot, expected)
    sha = expected or content_hash(bars)

    engine = get_engine()
    init_db(engine)  # creates any new tables (e.g. backtest_runs)
    for name in args.models:
        result = run_backtest(
            engine, MODELS[name], bars, sha, args.input_version, args.tickers
        )
        print(
            f"{name} {args.input_version}: run {result.run_id}, "
            f"{result.forecasts_written} forecasts written, {result.fits} fits, "
            f"{result.crossed_quantiles} crossed quantile rows, "
            f"{result.wall_seconds:.1f}s"
        )
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from fintech_larper.data.db import get_engine
    from fintech_larper.data.snapshot import load_snapshot
    from fintech_larper.evaluation.report import (
        attach_actuals,
        build_report,
        format_report,
        load_forecasts,
        save_report,
    )
    from fintech_larper.models import MODELS

    names = list(dict.fromkeys([args.baseline, *args.models]))  # baseline first
    unknown = [n for n in names if n not in MODELS]
    if unknown:
        print(f"unknown models: {unknown}; known: {sorted(MODELS)}", file=sys.stderr)
        return 2

    expected = SNAPSHOT_SHA256 if args.snapshot == SNAPSHOT_PATH else None
    bars = load_snapshot(args.snapshot, expected)
    fc = load_forecasts(
        get_engine(),
        {n: MODELS[n].version for n in names},
        args.input_version,
        args.tickers,
    )
    report = build_report(
        attach_actuals(fc, bars),
        args.input_version,
        baseline=args.baseline,
        models=names,
        reps=args.reps,
        seed=args.seed,
    )
    print(format_report(report))
    for path in save_report(report, args.out_dir / args.input_version):
        print(f"wrote {path}")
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

    p = sub.add_parser("backtest", help="walk-forward backtest; store forecasts")
    p.add_argument("models", nargs="+", help="model names, e.g. naive drift arima")
    p.add_argument("--input-version", default="V1", choices=sorted(INPUT_COLUMNS))
    p.add_argument("--tickers", nargs="+", default=list(SYMBOLS))
    p.add_argument("--snapshot", type=Path, default=SNAPSHOT_PATH)
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("report", help="score stored forecasts; print and save")
    p.add_argument("models", nargs="+", help="model names, e.g. drift arima")
    p.add_argument("--baseline", default="naive")
    p.add_argument("--input-version", default="V1", choices=sorted(INPUT_COLUMNS))
    p.add_argument("--tickers", nargs="+", default=list(SYMBOLS))
    p.add_argument("--snapshot", type=Path, default=SNAPSHOT_PATH)
    p.add_argument("--reps", type=int, default=1000, help="bootstrap replicates")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=Path("data/reports"))
    p.set_defaults(func=cmd_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
