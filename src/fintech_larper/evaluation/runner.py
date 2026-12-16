"""Backtest runner: walk a model through every origin and store its forecasts.

`generate_forecasts` is pure (no database), so it can be unit-tested.
`run_backtest` adds persistence: it skips (ticker, origin) pairs that are
already stored, writes per ticker so progress survives interruptions, and
records the run in `backtest_runs`.
"""

import hashlib
import logging
import platform
import re
import subprocess
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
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
from fintech_larper.models.quantiles import (
    MAPPING_RULE,
    SAMPLE_RULE,
    sample_quantiles,
    to_quantiles,
)

if TYPE_CHECKING:
    from fintech_larper.tracking import Tracker

log = logging.getLogger(__name__)

QUANTILE_KEYS = [f"{q:g}" for q in QUANTILES]
# Sampled paths of sample-based models (gitignored, like all of data/).
SAMPLES_DIR = Path("data/samples")


def level_keys(levels: Sequence[float]) -> list[str]:
    """JSON keys of the `quantiles` map, e.g. 0.025 -> "0.025"."""
    return [f"{q:g}" for q in levels]


WRITE_CHUNK = 5000
# Origins per stored chunk: a long backtest that is interrupted loses at most
# one chunk and resumes from the next one.
ORIGIN_CHUNK = 50


@dataclass
class GenerationStats:
    forecasts: int = 0
    crossed_quantiles: int = 0
    # Sample-based models: sampled prices <= 0 (kept in the stored paths; the
    # quantiles derived from them must still be positive).
    nonpositive_samples: int = 0
    fit_dates: list[pd.Timestamp] = field(default_factory=list)

    def add(self, other: "GenerationStats") -> None:
        self.forecasts += other.forecasts
        self.crossed_quantiles += other.crossed_quantiles
        self.nonpositive_samples += other.nonpositive_samples
        self.fit_dates += other.fit_dates


def iter_forecasts(
    model: Forecaster,
    frame: pd.DataFrame,
    origins: pd.DatetimeIndex,
    horizon: int = MAX_HORIZON,
    skip: frozenset[pd.Timestamp] = frozenset(),
    chunk: int | None = None,
    pool: Mapping[str, pd.DataFrame] | None = None,
) -> Iterator[tuple[pd.DataFrame, GenerationStats]]:
    """Run `model` over `origins` for one stock, yielding the forecasts of
    every `chunk` predicted origins (all at once if None). The model keeps
    its fitted state from one chunk to the next.

    `frame` is indexed by session_date and holds only the allowed input
    columns. Origins in `skip` are not predicted, but the refit schedule is
    still computed from the full origin list, so a resumed run refits at the
    same dates as an uninterrupted one.

    A `pooled` model is fit on every frame in `pool` (one per stock, this
    one included), each cut at the refit date by the runner, never by the
    model.

    Validation and the crossed-quantile count apply to the model's native
    output. A model with other native levels gets a `native` column too:
    its sorted native quantiles, before the spec §4 mapping. A sample-based
    model gets a `samples` column: the sampled prices at that horizon.
    """
    if model.pooled and pool is None:
        raise ValueError(f"{model.name} is pooled: pass every stock's frame")
    refits = refit_dates(origins, model.refit_every)
    levels = tuple(model.native_levels)
    sampled = model.output == "samples"
    keep_native = levels != QUANTILES and not sampled
    todo = origins[~origins.isin(list(skip))]
    stats = GenerationStats()
    rows: list[dict] = []
    fitted_at: pd.Timestamp | None = None
    done = 0

    for window in iter_windows(frame, todo, horizon):
        refit_at = latest_refit(refits, window.origin)
        if refit_at != fitted_at:
            if model.pooled:
                model.fit_pooled(
                    {t: history_until(f, refit_at) for t, f in pool.items()}
                )
            else:
                model.fit(history_until(frame, refit_at))
            fitted_at = refit_at
            stats.fit_dates.append(refit_at)

        raw = np.asarray(model.predict(window.history, horizon), dtype=float)
        if sampled:
            q = _quantiles_from_samples(model, raw, horizon, window.origin)
            stats.nonpositive_samples += int((raw <= 0).sum())
        else:
            if raw.shape != (horizon, len(levels)):
                raise ValueError(
                    f"{model.name} returned shape {raw.shape}, "
                    f"expected {(horizon, len(levels))}"
                )
            _check_prices(model, raw, window.origin)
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
            if sampled:
                row["samples"] = raw[:, h].astype(np.float32)
            rows.append(row)
        stats.forecasts += horizon
        done += 1
        if chunk is not None and done % chunk == 0:
            yield pd.DataFrame(rows), stats
            rows, stats = [], GenerationStats()

    if rows or stats.fit_dates:
        yield pd.DataFrame(rows), stats


def generate_forecasts(
    model: Forecaster,
    frame: pd.DataFrame,
    origins: pd.DatetimeIndex,
    horizon: int = MAX_HORIZON,
    skip: frozenset[pd.Timestamp] = frozenset(),
    pool: Mapping[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, GenerationStats]:
    """All forecasts of `iter_forecasts` in one frame (no database)."""
    frames, stats = [], GenerationStats()
    for df, part in iter_forecasts(model, frame, origins, horizon, skip, pool=pool):
        frames.append(df)
        stats.add(part)
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), stats


def _check_prices(model: Forecaster, values: np.ndarray, origin) -> None:
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError(
            f"{model.name} returned non-finite or non-positive prices "
            f"at origin {origin.date()}"
        )


def _quantiles_from_samples(
    model: Forecaster, paths: np.ndarray, horizon: int, origin
) -> np.ndarray:
    """The V1 quantiles of sampled paths (spec §4). Individual paths may hold
    non-positive prices; the quantiles may not, because metrics take logs."""
    if paths.ndim != 2 or paths.shape[1] != horizon or paths.shape[0] < 2:
        raise ValueError(
            f"{model.name} returned paths of shape {paths.shape}, "
            f"expected (n_paths >= 2, {horizon})"
        )
    if not np.isfinite(paths).all():
        raise ValueError(
            f"{model.name} returned non-finite paths at origin {origin.date()}"
        )
    q = sample_quantiles(paths)
    _check_prices(model, q, origin)
    return q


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
    if model.output == "samples":
        config["output"] = "samples"
        config["sample_quantiles"] = SAMPLE_RULE
    elif tuple(model.native_levels) != QUANTILES:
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


def samples_path(
    root: Path,
    input_version: str,
    model: Forecaster,
    run_id: int,
    ticker: str,
    first_origin: pd.Timestamp,
) -> Path:
    """Where one chunk of one run's sampled paths for one stock is stored."""
    run_dir = root / input_version / f"{model.name}-v{model.version}" / f"run{run_id}"
    return run_dir / ticker / f"{first_origin.date()}.parquet"


def write_samples(df: pd.DataFrame, path: Path) -> Path:
    """Store the sampled prices: one row per (origin, horizon), with the
    `samples` column as a float32 list. These are the model's raw output;
    quantiles or other summaries can be re-derived without re-running."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df[["origin_date", "horizon", "target_date", "samples"]].copy()
    out["samples"] = out["samples"].map(lambda a: np.asarray(a, np.float32))
    out.to_parquet(path, index=False)
    return path


def stock_frame(bars: pd.DataFrame, ticker: str, input_version: str) -> pd.DataFrame:
    """One stock's rows, indexed by session_date, restricted to the input
    columns of `input_version` (the model's whole information set)."""
    columns = list(INPUT_COLUMNS[input_version])
    one = bars[bars["ticker"] == ticker]
    if one.empty:
        raise ValueError(f"No bars for {ticker}")
    return one.set_index("session_date")[columns].sort_index()


def source_runs(
    engine: Engine, model: str, model_version: str, input_version: str
) -> list[dict[str, Any]]:
    """Every backtest run that wrote forecasts for this model, oldest first.
    An interrupted and resumed backtest spreads its forecasts over several
    runs, a failed one included."""
    query = (
        select(
            backtest_runs.c.id,
            backtest_runs.c.status,
            backtest_runs.c.git_sha,
            backtest_runs.c.snapshot_sha256,
            backtest_runs.c.forecasts_written,
        )
        .where(
            backtest_runs.c.model == model,
            backtest_runs.c.model_version == model_version,
            backtest_runs.c.input_version == input_version,
            backtest_runs.c.forecasts_written > 0,
        )
        .order_by(backtest_runs.c.id)
    )
    with engine.connect() as conn:
        return [dict(row) for row in conn.execute(query).mappings()]


def forecasts_sha256(fc: pd.DataFrame) -> str:
    """sha256 of stored forecasts as `report.load_forecasts` returns them,
    independent of row order: the exact input a derived model read."""
    keys = ["model", "ticker", "origin_date", "horizon"]
    canonical = fc.sort_values(keys).reset_index(drop=True)
    canonical = canonical[sorted(canonical.columns)]
    payload = canonical.to_csv(index=False, date_format="%Y-%m-%d").encode()
    return hashlib.sha256(payload).hexdigest()


def source_provenance(
    model: Forecaster,
    runs: Mapping[str, list[dict[str, Any]]],
    stored: pd.DataFrame,
    snapshot_sha256: str,
) -> dict[str, Any]:
    """The run record's `sources` entry: for each source model, its version,
    the backtest runs behind its stored forecasts, how many were read and
    their hash. Refuses sources without runs or run on another snapshot."""
    provenance = {}
    for source in model.sources:
        found = runs.get(source.name) or []
        if not found:
            raise ValueError(
                f"{model.name} reads {source.name}, which has no backtest run: "
                f"run `fintech-larper backtest {source.name}` first"
            )
        other = {r["snapshot_sha256"] for r in found} - {snapshot_sha256}
        if other:
            raise ValueError(
                f"{source.name} was run on snapshot {sorted(other)}, not "
                f"{snapshot_sha256}"
            )
        rows = stored[stored["model"] == source.name]
        provenance[source.name] = {
            "model_version": source.version,
            "backtest_runs": [
                {k: r[k] for k in ("id", "status", "git_sha", "forecasts_written")}
                for r in found
            ],
            "forecasts_read": len(rows),
            "forecasts_sha256": forecasts_sha256(rows),
        }
    return provenance


def load_sources(
    engine: Engine,
    model: Forecaster,
    input_version: str,
    tickers: Sequence[str],
    snapshot_sha256: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The stored forecasts of `model.sources` for `tickers`, and their
    provenance for the run record (`source_provenance`)."""
    from fintech_larper.evaluation.report import load_forecasts

    versions = {s.name: s.version for s in model.sources}
    stored = load_forecasts(engine, versions, input_version, tickers)
    runs = {
        name: source_runs(engine, name, version, input_version)
        for name, version in versions.items()
    }
    return stored, source_provenance(model, runs, stored, snapshot_sha256)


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
    samples_dir: Path = SAMPLES_DIR,
    input_snapshots: Mapping[str, str] | None = None,
) -> BacktestResult:
    """Backtest one model on every ticker and store its forecasts.

    With a `tracker`, the run is also logged to the `<V>-backtest` MLflow
    experiment: params at the start, per-ticker progress, cost at the end.
    A sample-based model's paths go to Parquet files under `samples_dir`
    (and to MLflow as artifacts). A `pooled` model is fit on every ticker of
    the run at each refit date, whichever ticker it is forecasting.

    `bars` must hold every column of `input_version` (V3: see
    `data.inputs.load_inputs`). `input_snapshots` ({dataset: sha256}) records
    the other snapshots behind those columns in the run's config.

    A model with `sources` (built from stored forecasts) gets each stock's
    stored source forecasts before its first origin; the run's config
    records the source runs and a hash of what was read (`load_sources`).
    """
    if input_version not in INPUT_COLUMNS:
        raise ValueError(f"Unknown input version {input_version!r}")

    probe = model_cls()
    # A model built from stored forecasts: load them before the run is
    # recorded, so a missing or mismatched source fails without a run row.
    stored, provenance = (
        load_sources(engine, probe, input_version, tickers, snapshot_sha256)
        if probe.sources
        else (None, None)
    )
    record = {
        "model": probe.name,
        "model_version": probe.version,
        "input_version": input_version,
        "config": run_config(probe)
        | ({"input_snapshots": dict(input_snapshots)} if input_snapshots else {})
        | ({"sources": provenance} if provenance else {}),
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
    written = crossed = fits = nonpositive = 0
    sample_files: list[Path] = []
    fit_files: list[Path] = []
    try:
        frames = {t: stock_frame(bars, t, input_version) for t in tickers}
        for ticker in tickers:
            frame = frames[ticker]
            origins = forecast_origins(frame.index, train_end, eval_end)
            model = model_cls()  # fresh state per stock
            if stored is not None:
                model.use_stored(stored[stored["ticker"] == ticker])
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
            stats = GenerationStats()
            chunks = iter_forecasts(
                model,
                frame,
                origins,
                skip=skip,
                chunk=ORIGIN_CHUNK,
                pool=frames if model.pooled else None,
            )
            for df, part in chunks:
                # Stored as soon as each chunk is done, so an interrupted run
                # resumes from the next chunk.
                if not df.empty:
                    written += write_forecasts(engine, df, model, input_version, ticker)
                    if "samples" in df:
                        where = samples_path(
                            samples_dir,
                            input_version,
                            model,
                            run_id,
                            ticker,
                            df["origin_date"].iloc[0],
                        )
                        sample_files.append(write_samples(df, where))
                stats.add(part)
                nonpositive += part.nonpositive_samples
                crossed += part.crossed_quantiles
                fits += len(part.fit_dates)
                log.debug(
                    "%s %s: %d forecasts so far", model.name, ticker, stats.forecasts
                )
            seconds = time.perf_counter() - t0
            fit_files += [p for p in model.artifacts() if p not in fit_files]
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
                    }
                    | (
                        {f"failed_fits/{ticker}": len(model.failed_fits)}
                        if hasattr(model, "failed_fits")
                        else {}
                    )
                    | (
                        {f"nonpositive_samples/{ticker}": stats.nonpositive_samples}
                        if model.output == "samples"
                        else {}
                    ),
                )
    except BaseException as exc:  # also Ctrl-C: never leave a run "running"
        error = str(exc) or type(exc).__name__
        _finish(engine, run_id, "failed", written, crossed, fits, started, error)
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
            }
            | ({"nonpositive_samples": nonpositive} if sample_files else {}),
        )
        if sample_files or fit_files:
            tracker.log_artifacts(ml_run, sample_files + fit_files)
        tracker.end_run(ml_run)
    if nonpositive:
        log.warning("%s: %d sampled prices <= 0 (kept)", probe.name, nonpositive)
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
