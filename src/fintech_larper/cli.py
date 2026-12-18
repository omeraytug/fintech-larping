"""Command-line entry point: `fintech-larper <command>`."""

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

from fintech_larper.config import (
    EARNINGS_START,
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
    rows = ", ".join(f"{n} {table}" for table, n in result.rows.items())
    print(f"Run {result.run_id}: upserted {result.rows_upserted} rows ({rows}).")
    return 0


def cmd_snapshot(args: argparse.Namespace) -> int:
    from fintech_larper.data.db import get_engine
    from fintech_larper.data.snapshot import SnapshotMismatchError, export_snapshot

    engine = get_engine()
    refused = 0
    for dataset in args.datasets:
        start = args.earnings_start if dataset == "earnings" else args.start
        try:
            info = export_snapshot(engine, args.out_dir, start, args.end, dataset)
        except SnapshotMismatchError as exc:
            print(exc, file=sys.stderr)
            refused += 1
            continue
        action = "Wrote" if info.written else "Unchanged:"
        print(f"{action} {info.rows} rows in {info.path}")
        print(f"sha256: {info.sha256}")
    return 1 if refused else 0


def cmd_backtest(args: argparse.Namespace) -> int:
    from fintech_larper.data.db import get_engine, init_db
    from fintech_larper.data.inputs import load_inputs
    from fintech_larper.evaluation.runner import run_backtest
    from fintech_larper.models import MODELS

    # The frozen bars snapshot is verified against its recorded hash; any
    # other bars file is accepted and its own hash is recorded with the run.
    # V3 also reads the market and earnings snapshots, always verified.
    bars, hashes = load_inputs(args.input_version, args.snapshot)
    sha = hashes.pop("bars")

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
            input_snapshots=hashes or None,
        )
        print(
            f"{name} {args.input_version}: run {result.run_id}, "
            f"{result.forecasts_written} forecasts written, {result.fits} fits, "
            f"{result.crossed_quantiles} crossed quantile rows, "
            f"{result.wall_seconds:.1f}s"
        )
    return 0


def cmd_kronos_ft_validate(args: argparse.Namespace) -> int:
    """The pre-registered inner validation of Kronos fine-tuned (spec §3).

    Results are saved after every fine-tune; run it again to resume."""
    import json

    from fintech_larper.data.snapshot import load_snapshot
    from fintech_larper.evaluation.runner import current_git_sha, stock_frame
    from fintech_larper.models.gpu import default_device
    from fintech_larper.models.kronos import GROUP
    from fintech_larper.models.kronos_ft import _shared_trainer, inner_validation

    bars = load_snapshot(SNAPSHOT_PATH, SNAPSHOT_SHA256)
    histories = {t: stock_frame(bars, t, "V1") for t in SYMBOLS}
    path = args.out
    saved = json.loads(path.read_text()) if path.exists() else {"results": []}
    git_sha = current_git_sha()
    written = (saved.get("git_sha"), saved.get("snapshot_sha256"))
    if saved["results"] and written != (git_sha, SNAPSHOT_SHA256):
        print(
            f"{path} was written at commit {written[0]} on snapshot "
            f"{written[1]}; now {git_sha} on {SNAPSHOT_SHA256}. Move it away to "
            "start over",
            file=sys.stderr,
        )
        return 1

    def save(extra: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(saved | extra, indent=1))

    results = list(saved["results"])
    header = {"snapshot_sha256": SNAPSHOT_SHA256, "git_sha": git_sha}

    def on_result(entry: dict) -> None:
        results.append(entry)
        save(header | {"results": results})

    backend = _shared_trainer(args.device or default_device(GROUP))
    summary = inner_validation(histories, backend, saved["results"], on_result)
    saved = header | summary | {"hardware": _kronos_ft_hardware()}
    save({})
    print(json.dumps({k: v for k, v in saved.items() if k != "results"}, indent=1))
    for r in sorted(summary["results"], key=lambda r: r["valid_loss"]):
        print(
            f"lr {r['learning_rate']:g}  steps {r['steps']:>4}  seed {r['seed']}  "
            f"valid {r['valid_loss']:.4f}  train {r['final_train_loss']:.4f}  "
            f"{r['train_seconds']:.0f}s"
        )
    print(f"wrote {path}")

    tracker = _tracker(args)
    if tracker is not None:
        metrics = {
            "pretrained_valid_loss": saved["pretrained_valid_loss"],
            "seed_spread": saved["seed_spread"],
        }
        if saved["gap_to_runner_up"] is not None:
            metrics["gap_to_runner_up"] = saved["gap_to_runner_up"]
        for r in saved["results"]:
            name = f"lr{r['learning_rate']:g}_steps{r['steps']}_seed{r['seed']}"
            metrics[f"valid_loss/{name}"] = r["valid_loss"]
            metrics[f"train_seconds/{name}"] = r["train_seconds"]
        _track_validation(
            tracker,
            "V1-kronos-ft-validation",
            "kronos-base-ft inner validation",
            saved,
            path,
            metrics,
        )
    return 0


def _kronos_ft_hardware() -> str:
    from fintech_larper.evaluation.runner import _hardware
    from fintech_larper.models.kronos_ft import KronosFineTunedForecaster

    return _hardware(KronosFineTunedForecaster())


def _track_validation(
    tracker, experiment: str, run_name: str, saved: dict, path: Path, metrics: dict
) -> None:
    """Log an inner validation to MLflow: its data, its selection, every
    entry's score (`metrics`) and the saved record."""
    from fintech_larper.tracking import flatten

    run = tracker.start_run(
        experiment,
        run_name,
        tags={"git_sha": saved["git_sha"] or "unknown", "hardware": saved["hardware"]},
    )
    params = {
        "snapshot_sha256": saved["snapshot_sha256"],
        "selected": saved["selected"],
    }
    for key in ("train_windows", "valid_windows", "train_rows", "valid_rows"):
        if key in saved:
            params[key] = saved[key]
    tracker.log_params(run, flatten(params))
    tracker.log_metrics(run, metrics)
    tracker.log_artifacts(run, [path])
    tracker.end_run(run)


def cmd_xgboost_validate(args: argparse.Namespace) -> int:
    """The pre-registered inner validation of XGBoost (spec §3), on the CPU
    (about 5 minutes). Results go to `--out`, which must not exist yet: it is
    the record behind the selected tree settings."""
    import json
    import time

    if args.out.exists():
        print(
            f"{args.out} already holds an inner validation. Move it away to start over",
            file=sys.stderr,
        )
        return 1

    from fintech_larper.data.snapshot import load_snapshot
    from fintech_larper.evaluation.runner import _hardware, current_git_sha, stock_frame
    from fintech_larper.models.xgb import (
        XGBoostForecaster,
        inner_validation,
        xgboost_version,
    )

    bars = load_snapshot(SNAPSHOT_PATH, SNAPSHOT_SHA256)
    histories = {t: stock_frame(bars, t, "V1") for t in SYMBOLS}
    t0 = time.perf_counter()
    summary = inner_validation(histories)
    saved = {
        "snapshot_sha256": SNAPSHOT_SHA256,
        "git_sha": current_git_sha(),
        "xgboost": xgboost_version(),
        "hardware": _hardware(XGBoostForecaster()),
        "wall_seconds": time.perf_counter() - t0,
    } | summary
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(saved, indent=1))

    print(json.dumps({k: v for k, v in saved.items() if k != "results"}, indent=1))
    for r in sorted(saved["results"], key=lambda r: r["valid_crps"])[:15]:
        print(
            f"depth {r['max_depth']}  min_child_weight {r['min_child_weight']:>3g}  "
            f"rounds {r['rounds']:>3}  seed {r['seed']}  "
            f"valid CRPS {r['valid_crps']:.4f}"
        )
    print(f"Gaussian reference {saved['gaussian_valid_crps']:.4f}; wrote {args.out}")

    tracker = _tracker(args)
    if tracker is not None:
        metrics = {
            "gaussian_valid_crps": saved["gaussian_valid_crps"],
            "seed_spread": saved["seed_spread"],
            "wall_seconds": saved["wall_seconds"],
        }
        if saved["gap_to_runner_up"] is not None:
            metrics["gap_to_runner_up"] = saved["gap_to_runner_up"]
        for r in saved["results"]:
            name = (
                f"depth{r['max_depth']}_mcw{r['min_child_weight']:g}"
                f"_rounds{r['rounds']}_seed{r['seed']}"
            )
            metrics[f"valid_crps/{name}"] = r["valid_crps"]
        _track_validation(
            tracker,
            "V1-xgboost-validation",
            "xgboost inner validation",
            saved,
            args.out,
            metrics,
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
        comparison_sources,
        cost_table,
        format_report,
        load_comparison,
        save_report,
    )
    from fintech_larper.evaluation.runner import latest_backtest
    from fintech_larper.models import MODELS

    unknown = [n for n in [args.baseline, *args.models] if n not in MODELS]
    if unknown:
        print(f"unknown models: {unknown}; known: {sorted(MODELS)}", file=sys.stderr)
        return 2
    expected = SNAPSHOT_SHA256 if args.snapshot == SNAPSHOT_PATH else None
    bars = load_snapshot(args.snapshot, expected)
    sha = expected or content_hash(bars)
    engine = get_engine()
    # {label: (model, input version)}; a baseline from another input version
    # is labelled "<name>@<version>".
    sources = comparison_sources(
        args.models, args.baseline, args.input_version, args.baseline_input_version
    )
    names = list(sources)  # baseline first
    baseline = names[0]
    fc = load_comparison(
        engine, sources, {n: m.version for n, m in MODELS.items()}, args.tickers
    )
    stored = fc.groupby("model").size().to_dict()
    out_dir = args.out_dir / args.input_version
    if baseline != "naive":
        # Keep the main tables, which are against naive.
        out_dir = out_dir / f"baseline-{baseline}"
    if args.origins_from:
        # Score only forecasts whose origin (and so every target) is on or
        # after the date, e.g. a pretraining cutoff (spec §7).
        fc = fc[fc["origin_date"] >= pd.Timestamp(args.origins_from)]
        if fc.empty:
            print(f"no forecasts with origins from {args.origins_from}")
            return 2
        out_dir = out_dir / f"origins-from-{args.origins_from}"
    joined = attach_actuals(fc, bars)
    earnings = None
    if args.earnings_windows:
        from fintech_larper.data.inputs import load_earnings_snapshot

        earnings = load_earnings_snapshot()
    report = build_report(
        joined,
        args.input_version,
        baseline=baseline,
        models=names,
        reps=args.reps,
        seed=args.seed,
        earnings=earnings,
    )
    report.pull = pull_table(joined, bars, reps=args.reps, seed=args.seed)
    runs = {
        label: latest_backtest(engine, name, MODELS[name].version, version)
        for label, (name, version) in sources.items()
    }
    report.cost = cost_table(runs, stored)
    report.origins_from = args.origins_from.isoformat() if args.origins_from else None
    print(format_report(report))
    written = save_report(report, out_dir)
    for path in written:
        print(f"wrote {path}")

    tracker = _tracker(args)
    if tracker is not None:
        parent = _track_report(tracker, runs, sources, report, written, sha, args)
        print(f"MLflow: logged report run {parent} ({len(names)} model runs)")
    return 0


def _track_report(
    tracker, runs, sources, report, written, snapshot_sha256, args
) -> str:
    from fintech_larper.evaluation.runner import current_git_sha
    from fintech_larper.models import MODELS
    from fintech_larper.tracking import track_report

    model_params, model_metrics = {}, {}
    for name in report.models:
        version = MODELS[sources[name][0]].version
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


def cmd_xgboost_inner_check(args: argparse.Namespace) -> int:
    """The inner check of V2 spec §3 and V3 spec §3: the recorded tree
    settings on the V1 inner split, with the features of two input versions
    (default V1 and V2). Reported only; it selects nothing. Results go to
    `--out` (default data/reports/<later version>/), which must not exist."""
    import json
    import time

    first, second = args.input_versions
    if first == second:
        print("give two different input versions", file=sys.stderr)
        return 2
    args.out = args.out or Path(f"data/reports/{second}/xgboost-inner-check.json")
    if args.out.exists():
        print(
            f"{args.out} already holds an inner check. Move it away to start over",
            file=sys.stderr,
        )
        return 1

    from fintech_larper.data.inputs import load_inputs
    from fintech_larper.evaluation.runner import _hardware, current_git_sha, stock_frame
    from fintech_larper.models.xgb import (
        XGBoostForecaster,
        inner_score,
        selected_settings,
        xgboost_version,
    )

    settings = selected_settings()
    if settings is None:
        print("no XGBoost tree settings recorded yet", file=sys.stderr)
        return 1
    # The V3 bars hold every earlier version's columns too.
    bars, hashes = load_inputs("V3" if "V3" in args.input_versions else "V1")
    t0 = time.perf_counter()
    scores = {
        version: inner_score(
            {t: stock_frame(bars, t, version) for t in SYMBOLS}, settings
        )
        for version in (first, second)
    }
    difference = f"{second.lower()}_minus_{first.lower()}"
    saved = {
        "snapshot_sha256": hashes.pop("bars"),
        **({"input_snapshots": hashes} if hashes else {}),
        "git_sha": current_git_sha(),
        "xgboost": xgboost_version(),
        "hardware": _hardware(XGBoostForecaster()),
        "wall_seconds": time.perf_counter() - t0,
        "selected": settings.as_dict(),
        "scores": scores,
        difference: scores[second]["valid_crps"] - scores[first]["valid_crps"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(saved, indent=1))
    for version, score in scores.items():
        print(f"{version}: validation CRPS {score['valid_crps']:.4f}")
    print(f"{second} - {first}: {saved[difference]:+.4f}; wrote {args.out}")

    tracker = _tracker(args)
    if tracker is not None:
        metrics = {
            f"valid_crps_{first.lower()}": scores[first]["valid_crps"],
            f"valid_crps_{second.lower()}": scores[second]["valid_crps"],
            difference: saved[difference],
            "wall_seconds": saved["wall_seconds"],
        }
        _track_validation(
            tracker,
            f"{second}-xgboost-inner-check",
            f"xgboost inner check {first} vs {second}",
            saved,
            args.out,
            metrics,
        )
    return 0


VOL_INNER_MODELS = (
    "naive-vol60",
    "cc60-earn",
    "gk60-earn",
    "har-earn",
    "gjrt-earn",
)


def cmd_vol_baselines_inner_check(args: argparse.Namespace) -> int:
    """The inner check of VOL_BASELINES_SPEC.md §6 (D15): the volatility
    baselines and `naive-vol60` on the V1 inner split, relative CRPS against
    `naive-vol60`, split by earnings window. Every snapshot is cut at
    2021-12-31 on read. Reported only; it selects nothing. Results go to
    `--out`, which must not exist."""
    import json
    import time

    if args.out.exists():
        print(
            f"{args.out} already holds an inner check. Move it away to start over",
            file=sys.stderr,
        )
        return 1

    from fintech_larper.config import TRAIN_END
    from fintech_larper.data.inputs import load_inputs_until
    from fintech_larper.evaluation.inner import inner_check
    from fintech_larper.evaluation.runner import _hardware, current_git_sha, stock_frame
    from fintech_larper.models import MODELS

    bars, earnings, hashes = load_inputs_until(TRAIN_END)
    frames = {t: stock_frame(bars, t, "V3") for t in SYMBOLS}
    t0 = time.perf_counter()
    summary = inner_check(
        [MODELS[name] for name in args.models], frames, args.baseline, earnings
    )
    saved = {
        "data_until": str(TRAIN_END),
        "file_sha256": hashes,
        "git_sha": current_git_sha(),
        "hardware": _hardware(),
        "wall_seconds": time.perf_counter() - t0,
        **summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(saved, indent=1))
    for row in saved["relative_crps"]:
        if row["model"] != args.baseline:
            print(
                f"{row['model']:<12} {row['horizon']:>6}: {row['estimate']:.3f} "
                f"[{row['lo']:.3f}, {row['hi']:.3f}]"
            )
    print(f"relative CRPS against {args.baseline}; wrote {args.out}")

    tracker = _tracker(args)
    if tracker is not None:
        run = tracker.start_run(
            "V3-vol-baselines-inner-check",
            "vol baselines inner check",
            tags={
                "git_sha": saved["git_sha"] or "unknown",
                "hardware": saved["hardware"],
            },
        )
        tracker.log_params(
            run,
            {f"file_sha256_{k}": v for k, v in hashes.items()}
            | {"until": str(TRAIN_END)},
        )
        tracker.log_metrics(
            run,
            {
                f"rel_crps_{r['horizon']}/{r['model']}": r["estimate"]
                for r in saved["relative_crps"]
            }
            | {"wall_seconds": saved["wall_seconds"]},
        )
        tracker.log_artifacts(run, [args.out])
        tracker.end_run(run)
    return 0


def cmd_xgboost_earn_inner_check(args: argparse.Namespace) -> int:
    """The inner check of XGBOOST_EARN_SPEC.md §3.6: xgboost-earn, XGBoost
    V3, XGBoost V3 on xgboost-earn's rows, cc60-earn and naive-vol60 on the
    V1 inner split, each XGBoost model fit once on targets up to 2020-06-30
    (D7), relative CRPS against cc60-earn in price space, split by earnings
    window. Every snapshot is cut at 2021-12-31 on read. Reported only; it
    selects nothing. Results go to `--out`, which must not exist."""
    from fintech_larper.models.xgb_earn import INNER_MODELS, XGBoostEarnInner

    return _earn_inner_check(
        args,
        INNER_MODELS,
        ("cc60-earn", "naive-vol60"),
        XGBoostEarnInner,
        "V3-xgboost-earn-inner-check",
        "xgboost-earn inner check",
    )


def cmd_xgboost_earn_early_inner_check(args: argparse.Namespace) -> int:
    """The inner check of XGBOOST_EARN_EARLY_SPEC.md §4: xgboost-earn-early,
    xgboost-earn and cc60-earn on the V1 inner split, as
    `xgboost-earn-inner-check`, with the training rows of each part of the
    row rule. Reported only; it selects nothing."""
    from fintech_larper.models.xgb_earn import (
        EARLY_INNER_MODELS,
        XGBoostEarnEarlyInner,
    )

    return _earn_inner_check(
        args,
        EARLY_INNER_MODELS,
        ("cc60-earn",),
        XGBoostEarnEarlyInner,
        "V3-xgboost-earn-early-inner-check",
        "xgboost-earn-early inner check",
    )


def _earn_inner_check(
    args: argparse.Namespace,
    inner_models: tuple,
    other_models: tuple[str, ...],
    leaf_model: type,
    run_key: str,
    run_title: str,
) -> int:
    """One fit of each of `inner_models` on targets up to 2020-06-30, scored
    with `other_models` on the inner split against cc60-earn; their training
    rows and the h1 leaf cover of `leaf_model`."""
    import json
    import time

    if args.out.exists():
        print(
            f"{args.out} already holds an inner check. Move it away to start over",
            file=sys.stderr,
        )
        return 1

    from fintech_larper.config import TRAIN_END
    from fintech_larper.data.inputs import load_inputs_until
    from fintech_larper.evaluation.inner import inner_check, inner_origins
    from fintech_larper.evaluation.runner import _hardware, current_git_sha, stock_frame
    from fintech_larper.evaluation.walk_forward import history_until
    from fintech_larper.models import MODELS
    from fintech_larper.models.xgb import RECORD, selected_settings, xgboost_version
    from fintech_larper.models.xgb_earn import leaf_cover

    settings = selected_settings()
    if settings is None:
        print("no XGBoost tree settings recorded yet", file=sys.stderr)
        return 1
    bars, earnings, hashes = load_inputs_until(TRAIN_END)
    frames = {t: stock_frame(bars, t, "V3") for t in SYMBOLS}
    models = [*inner_models, *(MODELS[name] for name in other_models)]
    t0 = time.perf_counter()
    summary = inner_check(models, frames, "cc60-earn", earnings)
    wall = time.perf_counter() - t0

    # The one fit of each XGBoost model: its rows, and how the h1 trees
    # treat the rows that may hold a release (spec §3.2's row-count argument).
    fit_at = inner_origins(frames[SYMBOLS[0]].index)[0]
    cut = {t: history_until(f, fit_at) for t, f in frames.items()}
    training = {}
    for cls in inner_models:
        model = cls()
        if not model.load_cached(cut):
            raise RuntimeError(f"no cached inner fit of {cls.name}")
        record = json.loads((model.cache_entry(cut)[0] / RECORD).read_text())
        training[cls.name] = {
            "fit_date": record["refit_date"],
            "rows_h1": record["rows"]["1"],
            "rows_h20": record["rows"]["20"],
            **(
                {"dropped_h1": record["rows_dropped"]["1"]}
                if "rows_dropped" in record
                else {}
            ),
            **(
                {
                    "by_part_h1": record["rows_by_part"]["1"],
                    "by_part_h20": record["rows_by_part"]["20"],
                }
                if "rows_by_part" in record
                else {}
            ),
        }
    earn = leaf_model()
    earn.load_cached(cut)
    rows = earn.row_source(cut)(1)
    may_release = rows.x[:, rows.features.index("earn_w")] > 0
    cover = leaf_cover(earn._boosters[0], rows, may_release)

    saved = {
        "data_until": str(TRAIN_END),
        "file_sha256": hashes,
        "git_sha": current_git_sha(),
        "hardware": _hardware(),
        "xgboost": xgboost_version(),
        "settings": settings.as_dict(),
        "wall_seconds": wall,
        "training": training,
        "leaf_cover_h1": cover,
        **summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(saved, indent=1))
    for row in saved["relative_crps"]:
        if row["model"] != "cc60-earn":
            print(
                f"{row['model']:<18} {row['horizon']:>6}: {row['estimate']:.3f} "
                f"[{row['lo']:.3f}, {row['hi']:.3f}]"
            )
    for row in saved.get("relative_crps_by_window", []):
        if row["model"] != "cc60-earn" and row["horizon"] in ("h1", "h1-20"):
            print(
                f"{row['model']:<18} {row['window']:<12} {row['horizon']:>6}: "
                f"{row['estimate']:.3f} [{row['lo']:.3f}, {row['hi']:.3f}]"
            )
    print(
        f"h1 leaf cover per row: median {cover['cover_per_row']['median']:.2f}; "
        f"{cover['masked_rows']} rows may hold a release"
    )
    print(f"relative CRPS against cc60-earn; wrote {args.out}")

    tracker = _tracker(args)
    if tracker is not None:
        run = tracker.start_run(
            run_key,
            run_title,
            tags={
                "git_sha": saved["git_sha"] or "unknown",
                "hardware": saved["hardware"],
            },
        )
        tracker.log_params(
            run,
            {f"file_sha256_{k}": v for k, v in hashes.items()}
            | {"until": str(TRAIN_END)}
            | {f"setting_{k}": v for k, v in settings.as_dict().items()},
        )
        tracker.log_metrics(
            run,
            {
                f"rel_crps_{r['horizon']}/{r['model']}": r["estimate"]
                for r in saved["relative_crps"]
            }
            | {"wall_seconds": wall},
        )
        tracker.log_artifacts(run, [args.out])
        tracker.end_run(run)
    return 0


POOL_COLUMNS = (
    "isin",
    "cusip",
    "name",
    "title",
    "stratum",
    "fund",
    "accession",
    "country",
    "balance",
    "value_usd",
    "pct",
    "price_usd",
)


def _write_once(path: Path, table) -> bool:
    """Write `table` as CSV unless `path` holds different content: the
    committed list and draw are never overwritten. True if written."""
    text = table.to_csv(index=False)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise RuntimeError(
                f"{path} exists with different content; committed files are "
                "never overwritten. Move it away only if the spec changes"
            )
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return True


def cmd_pool_draw(args: argparse.Namespace) -> int:
    """POOL_SPEC.md §2.1: the companies of the committed N-PORT filings of
    2021-12-31 and the fixed-seed draw of the pool. No network."""
    from fintech_larper.data import pool

    positions = pool.read_filings()
    table = pool.companies(positions)
    sample = pool.draw(table)
    columns = list(POOL_COLUMNS)
    for path, frame in ((pool.COMPANIES_PATH, table), (pool.SAMPLE_PATH, sample)):
        written = _write_once(path, frame[columns])
        print(f"{path}: {len(frame)} rows ({'written' if written else 'unchanged'})")
    print(
        "positions",
        len(positions),
        "| companies by stratum",
        table["stratum"].value_counts().to_dict(),
        "| drawn",
        sample["stratum"].value_counts().to_dict(),
        f"| seed {pool.SEED}",
    )
    return 0


def cmd_pool_tickers(args: argparse.Namespace) -> int:
    """POOL_SPEC.md §2.1: a ticker for each drawn company. OpenFIGI's answers
    are fetched once and saved; hand-set tickers come from the overrides
    file. Writes the tickers with their source."""
    import json

    import pandas as pd

    from fintech_larper.data import pool

    sample = pd.read_csv(pool.SAMPLE_PATH, dtype=str)
    if pool.OPENFIGI_PATH.exists():
        answers = json.loads(pool.OPENFIGI_PATH.read_text(encoding="utf-8"))
        print(f"OpenFIGI answers read from {pool.OPENFIGI_PATH}")
    else:
        print(f"Asking OpenFIGI for {len(sample)} companies (about 2 minutes)")
        answers = pool.openfigi_lookup(sample)
        pool.OPENFIGI_PATH.write_text(
            json.dumps(answers, indent=1, sort_keys=True), encoding="utf-8"
        )
    overrides = (
        pd.read_csv(pool.OVERRIDES_PATH, dtype=str, keep_default_na=False)
        if pool.OVERRIDES_PATH.exists()
        else pd.DataFrame(columns=["isin", "ticker", "note"])
    )
    tickers = pool.resolve_tickers(sample, answers, overrides)
    tickers.to_csv(pool.TICKERS_PATH, index=False)
    print(tickers["source"].value_counts().to_string())
    for source in ("openfigi-listings", "unresolved"):
        rows = tickers[tickers["source"] == source]
        if len(rows):
            print(f"\n{source}:")
            print(rows[["isin", "name", "ticker"]].to_string(index=False))
    print(f"wrote {pool.TICKERS_PATH}")
    return 0


POOL_SNAPSHOT_DIR = Path("data/snapshots")
POOL_RECORD_PATH = Path("pool/ingest_record.csv")
POOL_RECORD_COLUMNS = [
    "isin",
    "ticker",
    "source",
    "stratum",
    "status",
    "detail",
    "filing_price",
    "yahoo_price",
    "first_bar",
    "bars",
    "events",
    "earlier",
]


def _pool_snapshot_paths() -> dict[str, Path]:
    from fintech_larper.config import EARNINGS_START, EVAL_END, HISTORY_START

    return {
        dataset: POOL_SNAPSHOT_DIR
        / f"{dataset}_{start:%Y%m%d}_{EVAL_END:%Y%m%d}.parquet"
        for dataset, start in (
            ("pool_bars", HISTORY_START),
            ("pool_earnings", EARNINGS_START),
        )
    }


def _pool_counts(attempts) -> str:
    import pandas as pd

    source = attempts["source"].where(attempts["source"] == "override", "openfigi")
    table = pd.crosstab(attempts["status"], source, margins=True, margins_name="all")
    return table.to_string()


def cmd_pool_ingest(args: argparse.Namespace) -> int:
    """POOL_SPEC.md §2.2–2.3: Yahoo bars and earnings for the drawn
    companies, one at a time; resumes where a run stopped."""
    import logging

    import pandas as pd

    from fintech_larper.data import pool
    from fintech_larper.data.db import get_engine, init_db
    from fintech_larper.data.pool_ingest import PAUSE, ingest_pool, load_attempts

    frozen = [p for p in _pool_snapshot_paths().values() if p.exists()]
    if frozen:
        print(
            f"the pool snapshot is frozen ({frozen[0]}); nothing is fetched",
            file=sys.stderr,
        )
        return 1
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    tickers = pd.read_csv(pool.TICKERS_PATH, dtype=str, keep_default_na=False)
    sample = pd.read_csv(pool.SAMPLE_PATH, dtype=str)
    prices = sample.set_index("isin")["price_usd"].astype(float)
    engine = get_engine()
    init_db(engine)  # creates the pool tables if missing
    new = ingest_pool(
        engine,
        tickers,
        prices,
        limit=args.limit,
        pause=PAUSE if args.pause is None else args.pause,
    )
    print(f"\nthis run: {len(new)} companies")
    attempts = load_attempts(engine)
    if len(attempts):
        print(
            f"all runs: {attempts['isin'].nunique()} of {len(tickers)} companies tried"
        )
        print(_pool_counts(attempts))
        lost = attempts[attempts["status"] != "kept"]
        if len(lost) and args.show_lost:
            print(
                lost[["isin", "ticker", "source", "status", "detail"]].to_string(
                    index=False
                )
            )
    return 0


def cmd_pool_snapshot(args: argparse.Namespace) -> int:
    """Freeze the pool once every drawn company is decided: the two
    snapshots and the committed ingestion record (POOL_SPEC.md §2.2)."""
    import pandas as pd

    from fintech_larper.data import pool
    from fintech_larper.data.db import get_engine
    from fintech_larper.data.pool_ingest import load_attempts, to_attempt
    from fintech_larper.data.snapshot import SnapshotMismatchError, export_snapshot

    engine = get_engine()
    attempts = load_attempts(engine)
    tickers = pd.read_csv(pool.TICKERS_PATH, dtype=str, keep_default_na=False)
    try:  # every drawn company decided with the ticker it now has
        untried = to_attempt(tickers, attempts)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    if len(untried):
        print(
            f"{len(untried)} drawn companies not yet tried: run pool-ingest",
            file=sys.stderr,
        )
        return 1
    record = attempts[POOL_RECORD_COLUMNS].sort_values(["isin", "ticker"])
    record["first_bar"] = pd.to_datetime(record["first_bar"]).dt.strftime("%Y-%m-%d")
    try:  # the record last: a refused snapshot leaves it unwritten
        for dataset, path in _pool_snapshot_paths().items():
            start, end = (pd.Timestamp(x).date() for x in path.stem.split("_")[-2:])
            info = export_snapshot(engine, path.parent, start, end, dataset)
            action = "Wrote" if info.written else "Unchanged:"
            print(f"{action} {info.rows} rows in {info.path}\nsha256: {info.sha256}")
        _write_once(POOL_RECORD_PATH, record)
    except (RuntimeError, SnapshotMismatchError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"record: {POOL_RECORD_PATH}\n{_pool_counts(attempts)}")
    return 0


def cmd_xgboost_gain(args: argparse.Namespace) -> int:
    """V3 spec §4's feature-group diagnostic: the share of XGBoost's total
    gain from the OHLC, volume, market and earnings features, at each refit
    of the backtest (summed over the 20 horizon boosters), at the last refit
    and averaged over all refits. Reads the cached boosters of the backtest,
    found by the same key the backtest used; trains nothing."""
    import json

    import pandas as pd

    from fintech_larper.data.inputs import load_inputs
    from fintech_larper.evaluation.runner import stock_frame
    from fintech_larper.evaluation.walk_forward import (
        forecast_origins,
        history_until,
        refit_dates,
    )
    from fintech_larper.models import MODELS

    bars, hashes = load_inputs(args.input_version)
    frames = {t: stock_frame(bars, t, args.input_version) for t in SYMBOLS}
    origins = {t: forecast_origins(f.index) for t, f in frames.items()}
    first = origins[SYMBOLS[0]]
    if any(not o.equals(first) for o in origins.values()):
        print("the stocks have different origins", file=sys.stderr)
        return 1
    model = MODELS[args.model]()
    gains = {}
    for refit in refit_dates(first, model.refit_every):
        cut = {t: history_until(f, refit) for t, f in frames.items()}
        if not model.load_cached(cut):
            print(
                f"no cached {args.input_version} fit of {args.model} for "
                f"{refit.date()}: run `fintech-larper backtest {args.model} "
                f"--input-version {args.input_version}` first",
                file=sys.stderr,
            )
            return 1
        gains[refit.date().isoformat()] = model.group_gain()
    table = pd.DataFrame.from_dict(gains, orient="index")[list(model.feature_groups)]
    shares = table.div(table.sum(axis=1), axis=0)
    saved = {
        "model": args.model,
        "input_version": args.input_version,
        "snapshots": hashes,
        "refits": len(shares),
        "last_refit": shares.index[-1],
        "share_last_refit": shares.iloc[-1].to_dict(),
        "share_mean_over_refits": shares.mean().to_dict(),
        "share_by_refit": shares.to_dict(orient="index"),
        "total_gain_by_refit": table.to_dict(orient="index"),
    }
    out = args.out or Path(f"data/reports/{args.input_version}/{args.model}-gain.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(saved, indent=1))
    summary = pd.DataFrame(
        {
            f"last refit ({shares.index[-1]})": shares.iloc[-1],
            f"mean over {len(shares)} refits": shares.mean(),
        }
    )
    print("Share of total gain by feature group")
    print(summary.to_string(float_format="{:.3f}".format))
    print(f"wrote {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fintech-larper")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("db-init", help="create tables and seed tickers")
    p.set_defaults(func=cmd_db_init)

    p = sub.add_parser(
        "ingest", help="fetch, validate, and store bars, market series, earnings"
    )
    p.add_argument("--tickers", nargs="+", default=list(SYMBOLS))
    p.add_argument("--start", type=_date, default=HISTORY_START)
    p.add_argument(
        "--end",
        type=_date,
        default=date.today(),
        help="exclusive; defaults to today so a partial session is never stored",
    )
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser(
        "snapshot",
        help="export frozen Parquet snapshots",
        description="File names carry each dataset's range; config.py pins the "
        "files of the default ranges. An existing file is never overwritten.",
    )
    p.add_argument("--out-dir", type=Path, default=Path("data/snapshots"))
    p.add_argument("--start", type=_date, default=HISTORY_START)
    p.add_argument(
        "--earnings-start",
        type=_date,
        default=EARNINGS_START,
        help="start of the earnings snapshot",
    )
    p.add_argument("--end", type=_date, default=EVAL_END, help="inclusive")
    p.add_argument(
        "--datasets",
        nargs="+",
        choices=["bars", "market", "earnings"],
        default=["bars", "market", "earnings"],
    )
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
    p.add_argument(
        "--baseline-input-version",
        choices=sorted(INPUT_COLUMNS),
        default=None,
        help="take the baseline's forecasts from another input version "
        "(default: --input-version); it is labelled <baseline>@<version>",
    )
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
    p.add_argument(
        "--earnings-windows",
        action="store_true",
        help="also split relative CRPS by whether the forecast window holds an "
        "earnings session (V3 spec §4; reads the earnings snapshot)",
    )
    p.add_argument("--no-track", action="store_true", help="skip MLflow logging")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser(
        "kronos-ft-validate",
        help="Kronos fine-tuned: the pre-registered inner validation (GPU)",
    )
    p.add_argument(
        "--out", type=Path, default=Path("data/reports/V1/kronos-ft-validation.json")
    )
    p.add_argument("--device", default=None, help="default: cuda if available")
    p.add_argument("--no-track", action="store_true", help="skip MLflow logging")
    p.set_defaults(func=cmd_kronos_ft_validate)

    p = sub.add_parser(
        "xgboost-validate",
        help="XGBoost: the pre-registered inner validation (CPU)",
    )
    p.add_argument(
        "--out", type=Path, default=Path("data/reports/V1/xgboost-validation.json")
    )
    p.add_argument("--no-track", action="store_true", help="skip MLflow logging")
    p.set_defaults(func=cmd_xgboost_validate)

    p = sub.add_parser(
        "xgboost-inner-check",
        help="XGBoost: the fixed settings on the inner split, with the features "
        "of two input versions (default V1 vs V2)",
    )
    p.add_argument(
        "--input-versions",
        nargs=2,
        choices=sorted(INPUT_COLUMNS),
        default=["V1", "V2"],
        metavar="V",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="default: data/reports/<second version>/xgboost-inner-check.json",
    )
    p.add_argument("--no-track", action="store_true", help="skip MLflow logging")
    p.set_defaults(func=cmd_xgboost_inner_check)

    p = sub.add_parser(
        "vol-baselines-inner-check",
        help="Volatility baselines and naive-vol60 on the inner split, data up "
        "to 2021-12-31 only (VOL_BASELINES_SPEC.md §6, D15)",
    )
    p.add_argument("--models", nargs="+", default=list(VOL_INNER_MODELS))
    p.add_argument("--baseline", default="naive-vol60")
    p.add_argument(
        "--out",
        type=Path,
        default=Path("data/reports/V3/vol-baselines-inner-check.json"),
    )
    p.add_argument("--no-track", action="store_true", help="skip MLflow logging")
    p.set_defaults(func=cmd_vol_baselines_inner_check)

    p = sub.add_parser(
        "xgboost-gain",
        help="XGBoost: share of total gain by feature group over the backtest's "
        "cached refits (V3 spec §4)",
    )
    p.add_argument("--input-version", default="V3", choices=sorted(INPUT_COLUMNS))
    p.add_argument(
        "--model",
        default="xgboost",
        choices=["xgboost", "xgboost-earn", "xgboost-earn-early"],
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="default: data/reports/<input version>/<model>-gain.json",
    )
    p.set_defaults(func=cmd_xgboost_gain)

    p = sub.add_parser(
        "xgboost-earn-inner-check",
        help="xgboost-earn, XGBoost V3 (all rows and xgboost-earn's rows), "
        "cc60-earn and naive-vol60 on the inner split, data up to 2021-12-31 "
        "only (XGBOOST_EARN_SPEC.md §3.6)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("data/reports/V3/xgboost-earn-inner-check.json"),
    )
    p.add_argument("--no-track", action="store_true", help="skip MLflow logging")
    p.set_defaults(func=cmd_xgboost_earn_inner_check)

    p = sub.add_parser(
        "pool-draw",
        help="the pool's companies from the committed 2021-12-31 N-PORT filings "
        "and the fixed-seed draw (POOL_SPEC.md §2.1)",
    )
    p.set_defaults(func=cmd_pool_draw)

    p = sub.add_parser(
        "pool-tickers",
        help="a ticker for each drawn company, from OpenFIGI and hand-set "
        "overrides (POOL_SPEC.md §2.1)",
    )
    p.set_defaults(func=cmd_pool_tickers)

    p = sub.add_parser(
        "pool-ingest",
        help="Yahoo bars and earnings for the drawn companies, resumable "
        "(POOL_SPEC.md §2.3)",
    )
    p.add_argument("--limit", type=int, help="try at most this many companies")
    p.add_argument("--pause", type=float, help="seconds between companies")
    p.add_argument("--show-lost", action="store_true", help="list every lost company")
    p.set_defaults(func=cmd_pool_ingest)

    p = sub.add_parser(
        "pool-snapshot",
        help="freeze the pool snapshots and the ingestion record",
    )
    p.set_defaults(func=cmd_pool_snapshot)

    p = sub.add_parser(
        "xgboost-earn-early-inner-check",
        help="xgboost-earn-early, xgboost-earn and cc60-earn on the inner split, "
        "data up to 2021-12-31 only (XGBOOST_EARN_EARLY_SPEC.md §4)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("data/reports/V3/xgboost-earn-early-inner-check.json"),
    )
    p.add_argument("--no-track", action="store_true", help="skip MLflow logging")
    p.set_defaults(func=cmd_xgboost_earn_early_inner_check)

    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
