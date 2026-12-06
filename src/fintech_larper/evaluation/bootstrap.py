"""Relative skill vs a baseline, with paired moving-block bootstrap intervals
(V1 experiment spec §5.3).

Forecasts from overlapping 20-session trajectories are correlated across
neighboring origins, so origins are resampled in contiguous blocks of 20.
The **same** resampled origin dates are used for every model, stock and
horizon in a replicate, so comparisons stay paired and the correlation
between stocks is preserved.

A replicate's mean is a weighted mean of the original per-origin values,
with weights = how often each origin was drawn. That turns the whole
bootstrap into one matrix product instead of 1,000 Python loops.
"""

import numpy as np
import pandas as pd

from fintech_larper.evaluation.metrics import ALL_HORIZONS

ALL_TICKERS = "ALL"  # label for the geometric mean across stocks
BLOCK = 20
REPLICATES = 1000


def block_bootstrap_counts(
    n: int, block: int = BLOCK, reps: int = REPLICATES, seed: int = 0
) -> np.ndarray:
    """Moving-block bootstrap draw counts, shape (reps, n).

    Each replicate concatenates ⌈n / block⌉ blocks of `block` consecutive
    origins, with uniformly random start positions, truncated to n draws.
    """
    if not 1 <= block <= n:
        raise ValueError(f"block length {block} must be in [1, {n}]")
    rng = np.random.default_rng(seed)
    n_blocks = -(-n // block)
    starts = rng.integers(0, n - block + 1, size=(reps, n_blocks))
    drawn = (starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n]
    counts = np.zeros((reps, n))
    np.add.at(counts, (np.repeat(np.arange(reps), n), drawn.ravel()), 1)
    return counts


def metric_cube(
    scored: pd.DataFrame, metric: str
) -> tuple[np.ndarray, list[str], list[str], list[int], pd.DatetimeIndex]:
    """Arrange one score column as an array (model, ticker, horizon, origin).

    A leading `ALL_HORIZONS` slice holds the mean over horizons per origin.
    Raises if any model is missing a (ticker, horizon, origin) that another
    model has: relative metrics are only valid on identical origins.
    """
    models = sorted(scored["model"].unique())
    tickers = sorted(scored["ticker"].unique())
    horizons = sorted(int(h) for h in scored["horizon"].unique())
    origins = pd.DatetimeIndex(sorted(scored["origin_date"].unique()))

    full = pd.MultiIndex.from_product(
        [models, tickers, horizons, origins],
        names=["model", "ticker", "horizon", "origin_date"],
    )
    series = scored.set_index(["model", "ticker", "horizon", "origin_date"])[metric]
    if series.index.has_duplicates:
        raise ValueError("duplicate (model, ticker, horizon, origin) rows")
    values = series.reindex(full).to_numpy()
    if np.isnan(values).any():
        missing = series.reindex(full)[np.isnan(values)]
        counts = missing.groupby(level=["model", "ticker"]).size()
        raise ValueError(
            "incomplete forecast grid; missing rows per model/ticker:\n"
            f"{counts.to_string()}"
        )
    cube = values.reshape(len(models), len(tickers), len(horizons), len(origins))
    cube = np.concatenate([cube.mean(axis=2, keepdims=True), cube], axis=2)
    return cube, models, tickers, [ALL_HORIZONS, *horizons], origins


def relative_skill(
    scored: pd.DataFrame,
    metric: str,
    baseline: str = "naive",
    block: int = BLOCK,
    reps: int = REPLICATES,
    seed: int = 0,
    level: float = 0.95,
) -> pd.DataFrame:
    """mean(metric | model) / mean(metric | baseline), per ticker and horizon.

    Returns long rows `model, ticker, horizon, estimate, lo, hi` where
    `ticker == ALL_TICKERS` is the geometric mean across stocks and
    `horizon == ALL_HORIZONS` averages over h = 1 … 20. Values < 1 mean the
    model beats the baseline; [lo, hi] is the bootstrap percentile interval.
    """
    cube, models, tickers, horizons, origins = metric_cube(scored, metric)
    if baseline not in models:
        raise ValueError(f"baseline {baseline!r} not among models {models}")
    base = models.index(baseline)

    counts = block_bootstrap_counts(len(origins), block, reps, seed)
    point_means = cube.mean(axis=-1)  # (M, S, H)
    boot_means = cube @ counts.T / len(origins)  # (M, S, H, B)

    def ratios(means: np.ndarray) -> np.ndarray:
        rel = means / means[base]
        geo = np.exp(np.log(rel).mean(axis=1, keepdims=True))
        return np.concatenate([geo, rel], axis=1)  # ticker axis: ALL first

    estimate = ratios(point_means)
    boot = ratios(boot_means)
    alpha = (1 - level) / 2
    lo, hi = np.quantile(boot, [alpha, 1 - alpha], axis=-1)

    index = pd.MultiIndex.from_product(
        [models, [ALL_TICKERS, *tickers], horizons],
        names=["model", "ticker", "horizon"],
    )
    return pd.DataFrame(
        {"estimate": estimate.ravel(), "lo": lo.ravel(), "hi": hi.ravel()},
        index=index,
    ).reset_index()
