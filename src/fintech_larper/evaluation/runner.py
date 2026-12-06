"""Backtest runner: walk a model through every origin and store its forecasts.

`generate_forecasts` is pure (no database), so it can be unit-tested.
`run_backtest` adds persistence: it skips (ticker, origin) pairs that are
already stored, writes per ticker so progress survives interruptions, and
records the run in `backtest_runs`.
"""

import logging
import platform
import re
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine, func, insert, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from fintech_larper.config import (
    EVAL_END,
    INPUT_COLUMNS,
    MAX_HORIZON,
    MEDIAN_INDEX,
    QUANTILES,
    SYMBOLS,
    TRAIN_END,
)
from fintech_larper.data.schema import backtest_runs, forecasts
from fintech_larper.evaluation.walk_forward import (
    forecast_origins,
    history_until,
    iter_windows,
    latest_refit,
    refit_dates,
)
from fintech_larper.models.base import Forecaster
from fintech_larper.models.quantiles import MAPPING_RULE, to_quantiles

if TYPE_CHECKING:
    from fintech_larper.tracking import Tracker

log = logging.getLogger(__name__)

QUANTILE_KEYS = [f"{q:g}" for q in QUANTILES]


def level_keys(levels) -> list[str]:
    """JSON keys of the `quantiles` map, e.g. 0.025 -> "0.025"."""
    return [f"{q:g}" for q in levels]


WRITE_CHUNK = 5000


@dataclass
class GenerationStats:
    forecasts: int = 0
    crossed_quantiles: int = 0
    fit_dates: list[pd.Timestamp] = field(default_factory=list)


def generate_forecasts(
    model: Forecaster,
    frame: pd.DataFrame,
    origins: pd.DatetimeIndex,
    horizon: int = MAX_HORIZON,
    skip: frozenset[pd.Timestamp] = frozenset(),
) -> tuple[pd.DataFrame, GenerationStats]:
    """Run `model` over `origins` for one stock.

    `frame` is indexed by session_date and holds only the allowed input
    columns. Origins in `skip` are not predicted, but the refit schedule is
    still computed from the full origin list, so a resumed run refits at the
    same dates as an uninterrupted one.

    Validation and the crossed-quantile count apply to the model's native
    output. A model with other native levels gets a `native` column too:
    its sorted native quantiles, before the spec §4 mapping.
    """
    refits = refit_dates(origins, model.refit_every)
    levels = tuple(model.native_levels)
    keep_native = levels != QUANTILES
    todo = origins[~origins.isin(list(skip))]
    stats = GenerationStats()
    rows: list[dict] = []
    fitted_at: pd.Timestamp | None = None

    for window in iter_windows(frame, todo, horizon):
        refit_at = latest_refit(refits, window.origin)
        if refit_at != fitted_at:
            model.fit(history_until(frame, refit_at))
            fitted_at = refit_at
            stats.fit_dates.append(refit_at)

        raw = np.asarray(model.predict(window.history, horizon), dtype=float)
        if raw.shape != (horizon, len(levels)):
            raise ValueError(
                f"{model.name} returned shape {raw.shape}, "
                f"expected {(horizon, len(levels))}"
            )
        if not np.isfinite(raw).all() or (raw <= 0).any():
            raise ValueError(
                f"{model.name} returned non-finite or non-positive prices "
                f"at origin {window.origin.date()}"
            )
        crossed = (np.diff(raw, axis=1) < 0).any(axis=1)
        stats.crossed_quantiles += int(crossed.sum())
        raw = np.sort(raw, axis=1)
        q = to_quantiles(raw, levels)

        for h in range(horizon):
            row = {
                "origin_date": window.origin,
                "horizon": h + 1,
                "target_date": window.target_dates[h],
                "point": q[h, MEDIAN_INDEX],
                "quantiles": q[h],
            }
            if keep_native:
                row["native"] = raw[h]
            rows.append(row)
        stats.forecasts += horizon

    return pd.DataFrame(rows), stats


# --- Persistence -------------------------------------------------------------


@dataclass(frozen=True)
class BacktestResult:
    run_id: int
    forecasts_written: int
    crossed_quantiles: int
    fits: int
    wall_seconds: float


def current_git_sha() -> str | None:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return f"{sha}-dirty" if dirty else sha


def _cpu_name() -> str:
    """The CPU model, e.g. "Intel(R) Core(TM) i7-14700KF"; on Linux
    `platform.processor()` only says "x86_64"."""
    try:
        with open("/proc/cpuinfo") as f:
            match = re.search(r"^model name\s*:\s*(.+)$", f.read(), re.MULTILINE)
        if match:
            return match.group(1).strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _hardware(model: Forecaster | None = None) -> str:
    parts = [platform.platform(), _cpu_name(), f"python {platform.python_version()}"]
    accelerator = model.hardware() if model is not None else None
    if accelerator:
        parts.append(accelerator)
    return " | ".join(parts)


def run_config(model: Forecaster) -> dict[str, Any]:
    """The model's config, plus its native levels and the mapping rule when
    they differ from the V1 levels (spec §4), so stored native quantiles can
    be re-mapped later without re-running the model."""
    config = dict(model.config())
    if tuple(model.native_levels) != QUANTILES:
        config["native_levels"] = list(model.native_levels)
        config["quantile_mapping"] = MAPPING_RULE
    return config


def stored_origins(
    engine: Engine, model: Forecaster, input_version: str, ticker: str
) -> frozenset[pd.Timestamp]:
    """Origins already stored with all horizons for this model and ticker."""
    query = (
        select(forecasts.c.origin_date)
        .where(
            forecasts.c.model == model.name,
            forecasts.c.model_version == model.version,
            forecasts.c.input_version == input_version,
            forecasts.c.ticker == ticker,
        )
        .group_by(forecasts.c.origin_date)
        .having(func.count() == MAX_HORIZON)
    )
    with engine.connect() as conn:
        return frozenset(pd.Timestamp(d) for (d,) in conn.execute(query))


def write_forecasts(
    engine: Engine,
    df: pd.DataFrame,
    model: Forecaster,
    input_version: str,
    ticker: str,
) -> int:
    native_keys = level_keys(model.native_levels) if "native" in df else None
    records = []
    for row in df.itertuples(index=False):
        # One {level: price} map: the V1 levels, plus the native levels of a
        # model whose native levels differ. The two agree on shared levels.
        quantiles = dict(zip(QUANTILE_KEYS, map(float, row.quantiles)))
        if native_keys is not None:
            quantiles = dict(zip(native_keys, map(float, row.native))) | quantiles
        records.append(
            {
                "model": model.name,
                "model_version": model.version,
                "input_version": input_version,
                "ticker": ticker,
                "origin_date": row.origin_date.date(),
                "horizon": int(row.horizon),
                "target_date": row.target_date.date(),
                "point": float(row.point),
                "quantiles": quantiles,
            }
        )
    with engine.begin() as conn:
        for i in range(0, len(records), WRITE_CHUNK):
            stmt = pg_insert(forecasts).values(records[i : i + WRITE_CHUNK])
            stmt = stmt.on_conflict_do_update(
                index_elements=[
                    forecasts.c.model,
                    forecasts.c.model_version,
                    forecasts.c.input_version,
                    forecasts.c.ticker,
                    forecasts.c.origin_date,
                    forecasts.c.horizon,
                ],
                set_={
                    "target_date": stmt.excluded.target_date,
                    "point": stmt.excluded.point,
                    "quantiles": stmt.excluded.quantiles,
                    "created_at": func.now(),
                },
            )
            conn.execute(stmt)
    return len(records)


def stock_frame(bars: pd.DataFrame, ticker: str, input_version: str) -> pd.DataFrame:
    """One stock's rows, indexed by session_date, restricted to the input
    columns of `input_version` (the model's whole information set)."""
    columns = list(INPUT_COLUMNS[input_version])
    one = bars[bars["ticker"] == ticker]
    if one.empty:
        raise ValueError(f"No bars for {ticker}")
    return one.set_index("session_date")[columns].sort_index()


def run_backtest(
    engine: Engine,
    model_cls: type[Forecaster],
    bars: pd.DataFrame,
    snapshot_sha256: str,
    input_version: str = "V1",
    tickers: Sequence[str] = SYMBOLS,
    train_end: date = TRAIN_END,
    eval_end: date = EVAL_END,
    tracker: "Tracker | None" = None,
) -> BacktestResult:
    """Backtest one model on every ticker and store its forecasts.

    With a `tracker`, the run is also logged to the `<V>-backtest` MLflow
    experiment: params at the start, per-ticker progress, cost at the end.
    """
    if input_version not in INPUT_COLUMNS:
        raise ValueError(f"Unknown input version {input_version!r}")

    probe = model_cls()
    record = {
        "model": probe.name,
        "model_version": probe.version,
        "input_version": input_version,
        "config": run_config(probe),
        "tickers": list(tickers),
        "snapshot_sha256": snapshot_sha256,
        "git_sha": current_git_sha(),
        "hardware": _hardware(probe),
    }
    with engine.begin() as conn:
        run_id = conn.execute(
            insert(backtest_runs)
            .values(**record, status="running")
            .returning(backtest_runs.c.id)
        ).scalar_one()
    ml_run = _start_tracking(tracker, run_id, record, train_end, eval_end)

    started = time.perf_counter()
    written = crossed = fits = 0
    try:
        for ticker in tickers:
            frame = stock_frame(bars, ticker, input_version)
            origins = forecast_origins(frame.index, train_end, eval_end)
            model = model_cls()  # fresh state per stock
            skip = stored_origins(engine, model, input_version, ticker)
            log.info(
                "%s %s %s: %d origins (%d already stored)",
                model.name,
                input_version,
                ticker,
                len(origins),
                len(skip & set(origins)),
            )
            t0 = time.perf_counter()
            df, stats = generate_forecasts(model, frame, origins, skip=skip)
            if not df.empty:
                written += write_forecasts(engine, df, model, input_version, ticker)
            crossed += stats.crossed_quantiles
            fits += len(stats.fit_dates)
            seconds = time.perf_counter() - t0
            log.info(
                "%s %s: %d forecasts, %d fits, %.1fs",
                model.name,
                ticker,
                stats.forecasts,
                len(stats.fit_dates),
                seconds,
            )
            if ml_run:
                tracker.log_metrics(
                    ml_run,
                    {
                        f"forecasts/{ticker}": stats.forecasts,
                        f"fits/{ticker}": len(stats.fit_dates),
                        f"crossed_quantiles/{ticker}": stats.crossed_quantiles,
                        f"seconds/{ticker}": seconds,
                    },
                )
    except Exception as exc:
        _finish(engine, run_id, "failed", written, crossed, fits, started, str(exc))
        if ml_run:
            tracker.end_run(ml_run, "FAILED")
        raise

    wall = _finish(engine, run_id, "succeeded", written, crossed, fits, started)
    if ml_run:
        tracker.log_metrics(
            ml_run,
            {
                "forecasts_written": written,
                "fits": fits,
                "crossed_quantiles": crossed,
                "wall_seconds": wall,
            },
        )
        tracker.end_run(ml_run)
    return BacktestResult(run_id, written, crossed, fits, wall)


def _start_tracking(
    tracker: "Tracker | None",
    run_id: int,
    record: dict[str, Any],
    train_end: date,
    eval_end: date,
) -> str | None:
    if tracker is None:
        return None
    from fintech_larper.tracking import backtest_experiment, flatten

    tags = {
        "model": record["model"],
        "model_version": record["model_version"],
        "input_version": record["input_version"],
        "backtest_run_id": str(run_id),
        "snapshot_sha256": record["snapshot_sha256"],
        "git_sha": record["git_sha"] or "unknown",
        "hardware": record["hardware"],
    }
    ml_run = tracker.start_run(
        backtest_experiment(record["input_version"]),
        f"{record['model']} {record['input_version']} (run {run_id})",
        tags=tags,
    )
    tracker.log_params(
        ml_run,
        flatten(
            {
                "model": record["model"],
                "model_version": record["model_version"],
                "input_version": record["input_version"],
                "tickers": record["tickers"],
                "train_end": train_end.isoformat(),
                "eval_end": eval_end.isoformat(),
                "config": record["config"],
            }
        ),
    )
    return ml_run


def latest_backtest(
    engine: Engine, model: str, model_version: str, input_version: str
) -> dict[str, Any] | None:
    """The most recent succeeded run that wrote forecasts for this model.

    Its cost covers only that run: a backtest that was interrupted and
    resumed spreads its cost over several rows of `backtest_runs`.
    """
    query = (
        select(backtest_runs)
        .where(
            backtest_runs.c.model == model,
            backtest_runs.c.model_version == model_version,
            backtest_runs.c.input_version == input_version,
            backtest_runs.c.status == "succeeded",
            backtest_runs.c.forecasts_written > 0,
        )
        .order_by(backtest_runs.c.id.desc())
        .limit(1)
    )
    with engine.connect() as conn:
        row = conn.execute(query).mappings().first()
    return dict(row) if row else None


def _finish(
    engine: Engine,
    run_id: int,
    status: str,
    written: int,
    crossed: int,
    fits: int,
    started: float,
    error: str | None = None,
) -> float:
    wall = time.perf_counter() - started
    with engine.begin() as conn:
        conn.execute(
            update(backtest_runs)
            .where(backtest_runs.c.id == run_id)
            .values(
                status=status,
                finished_at=func.now(),
                forecasts_written=written,
                crossed_quantiles=crossed,
                fits=fits,
                wall_seconds=wall,
                error=error,
            )
        )
    return wall
