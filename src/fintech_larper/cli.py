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


def _tracker(args: argparse.Namespace):
    """The MLflow tracker unless --no-track or MLFLOW_TRACKING_URI is unset."""
    from fintech_larper.tracking import get_tracker

    tracker = None if args.no_track else get_tracker()
    if tracker is None:
        print("MLflow tracking off (set MLFLOW_TRACKING_URI to turn it on).")
    else:
        print(f"MLflow tracking to {tracker.uri}")
    return tracker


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
    tracker = _tracker(args)
    for name in args.models:
        result = run_backtest(
            engine,
            MODELS[name],
            bars,
            sha,
            args.input_version,
            args.tickers,
            tracker=tracker,
        )
        print(
            f"{name} {args.input_version}: run {result.run_id}, "
            f"{result.forecasts_written} forecasts written, {result.fits} fits, "
            f"{result.crossed_quantiles} crossed quantile rows, "
            f"{result.wall_seconds:.1f}s"
        )
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    import pandas as pd

    from fintech_larper.data.db import get_engine
    from fintech_larper.data.snapshot import content_hash, load_snapshot
    from fintech_larper.evaluation.pull import pull_table
    from fintech_larper.evaluation.report import (
        attach_actuals,
        build_report,
        cost_table,
        format_report,
        load_forecasts,
        save_report,
    )
    from fintech_larper.evaluation.runner import latest_backtest
    from fintech_larper.models import MODELS

    names = list(dict.fromkeys([args.baseline, *args.models]))  # baseline first
    unknown = [n for n in names if n not in MODELS]
    if unknown:
        print(f"unknown models: {unknown}; known: {sorted(MODELS)}", file=sys.stderr)
        return 2

    expected = SNAPSHOT_SHA256 if args.snapshot == SNAPSHOT_PATH else None
    bars = load_snapshot(args.snapshot, expected)
    sha = expected or content_hash(bars)
    engine = get_engine()
    fc = load_forecasts(
        engine,
        {n: MODELS[n].version for n in names},
        args.input_version,
        args.tickers,
    )
    stored = fc.groupby("model").size().to_dict()
    out_dir = args.out_dir / args.input_version
    if args.origins_from:
        # Score only forecasts whose origin (and so every target) is on or
        # after the date, e.g. a pretraining cutoff (spec §7).
        fc = fc[fc["origin_date"] >= pd.Timestamp(args.origins_from)]
        if fc.empty:
            print(f"no forecasts with origins from {args.origins_from}")
            return 2
        out_dir = out_dir / f"origins-from-{args.origins_from}"
    joined = attach_actuals(fc, bars)
    report = build_report(
        joined,
        args.input_version,
        baseline=args.baseline,
        models=names,
        reps=args.reps,
        seed=args.seed,
    )
    report.pull = pull_table(joined, bars, reps=args.reps, seed=args.seed)
    runs = {
        n: latest_backtest(engine, n, MODELS[n].version, args.input_version)
        for n in names
    }
    report.cost = cost_table(runs, stored)
    report.origins_from = args.origins_from.isoformat() if args.origins_from else None
    print(format_report(report))
    written = save_report(report, out_dir)
    for path in written:
        print(f"wrote {path}")

    tracker = _tracker(args)
    if tracker is not None:
        parent = _track_report(tracker, runs, report, written, sha, args)
        print(f"MLflow: logged report run {parent} ({len(names)} model runs)")
    return 0


def _track_report(tracker, runs, report, written, snapshot_sha256, args) -> str:
    from fintech_larper.evaluation.runner import current_git_sha
    from fintech_larper.models import MODELS
    from fintech_larper.tracking import track_report

    model_params, model_metrics = {}, {}
    for name in report.models:
        version = MODELS[name].version
        run = runs[name]
        params = {"model_version": version}
        if run is not None:
            params |= {
                "config": run["config"],
                "backtest.run_id": run["id"],
                "backtest.git_sha": run["git_sha"],
                "backtest.hardware": run["hardware"],
            }
            model_metrics[name] = {
                "backtest.wall_seconds": run["wall_seconds"],
                "backtest.fits": run["fits"],
                "backtest.crossed_quantiles": run["crossed_quantiles"],
            }
        model_params[name] = params

    return track_report(
        tracker,
        report,
        written,
        run_params={
            "baseline": report.baseline,
            "models": report.models,
            "tickers": list(args.tickers),
            "bootstrap.replicates": args.reps,
            "bootstrap.seed": args.seed,
            "snapshot": str(args.snapshot),
            "snapshot_sha256": snapshot_sha256,
            "origins_from": report.origins_from or "all",
        },
        model_params=model_params,
        model_metrics=model_metrics,
        tags={"git_sha": current_git_sha() or "unknown"},
    )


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
    p.add_argument("--no-track", action="store_true", help="skip MLflow logging")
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
    p.add_argument(
        "--origins-from",
        type=_date,
        default=None,
        help="score only origins on or after this date (e.g. a pretraining "
        "cutoff); tables go to <out-dir>/<V>/origins-from-<date>/",
    )
    p.add_argument("--no-track", action="store_true", help="skip MLflow logging")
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
