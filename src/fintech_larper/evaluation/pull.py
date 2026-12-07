"""Secondary diagnostic: pull toward the recent mean (V1 spec §5.4).

For each origin t, `z_t` is the close's z-score within the 40 sessions
ending at t (sample std). For each model, the predicted move
`100·ln(median / close_t)` is regressed on `z_t` by OLS, per stock and
horizon; the realized move `100·ln(close_{t+h} / close_t)` gets the same
regression and is the benchmark. A negative predicted slope is a pull
toward the recent mean; it is an error only where it differs from the
realized slope.

It describes behaviour and ranks nothing. Intervals use the same paired
moving-block bootstrap as the headline metrics (§5.3): one set of resampled
origin dates for every model, stock and horizon.
"""

import numpy as np
import pandas as pd

from fintech_larper.evaluation.bootstrap import (
    ALL_TICKERS,
    BLOCK,
    REPLICATES,
    block_bootstrap_counts,
    metric_cube,
)

WINDOW = 40  # Kronos's V1 context, fixed for every model (spec §5.4)
PULL_HORIZONS = (1, 5, 20)
REALIZED = "realized"  # pseudo-model: the realized moves
DECIMALS = 9  # moves in log % are rounded to 1e-9


def recent_z(bars: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    """`ticker, session_date, z`: each close's z-score within the `window`
    sessions ending at it (sample std, ddof 1). NaN for the first
    `window - 1` sessions of each stock."""
    b = bars[["ticker", "session_date", "close"]].sort_values(
        ["ticker", "session_date"]
    )
    roll = b.groupby("ticker")["close"].rolling(window)
    mean = roll.mean().reset_index(level=0, drop=True)
    std = roll.std().reset_index(level=0, drop=True)
    return b[["ticker", "session_date"]].assign(z=(b["close"] - mean) / std)


def _slopes(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted OLS slopes of y on x along the last axis of x and y.

    x: (S, n); y: (M, S, H, n); w: (B, n) weights (bootstrap draw counts).
    Returns (M, S, H, B)."""
    total = w.sum(axis=1)  # (B,)
    sx = x @ w.T  # (S, B)
    sxx = (x * x) @ w.T
    sy = y @ w.T  # (M, S, H, B)
    sxy = (x[None, :, None, :] * y) @ w.T
    cov = sxy - sx[None, :, None, :] * sy / total
    var = sxx - sx * sx / total
    return cov / var[None, :, None, :]


def _spearman(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Spearman correlation of y with x along the last axis; NaN where y is
    constant (e.g. naive, whose median never moves).
    x: (S, n); y: (M, S, H, n). Returns (M, S, H)."""
    rx = pd.DataFrame(x.T).rank().to_numpy().T
    ry = np.apply_along_axis(lambda v: pd.Series(v).rank().to_numpy(), -1, y)
    rx = rx - rx.mean(axis=-1, keepdims=True)
    ry = ry - ry.mean(axis=-1, keepdims=True)
    num = (rx[None, :, None, :] * ry).sum(axis=-1)
    den = np.sqrt((rx * rx).sum(axis=-1)[None, :, None] * (ry * ry).sum(axis=-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def pull_table(
    df: pd.DataFrame,
    bars: pd.DataFrame,
    horizons: tuple[int, ...] = PULL_HORIZONS,
    window: int = WINDOW,
    block: int = BLOCK,
    reps: int = REPLICATES,
    seed: int = 0,
    level: float = 0.95,
) -> pd.DataFrame:
    """Long rows `model, ticker, horizon, slope, lo, hi, spearman`.

    `df` holds forecasts joined with actuals (`report.attach_actuals`);
    `bars` must reach `window - 1` sessions before the first origin. Slopes
    are in log % per unit of z. `model == REALIZED` is the realized move.
    `ticker == ALL_TICKERS` is the mean of the per-stock slopes (and of the
    Spearman correlations), a summary of the per-stock rows.
    """
    df = df[df["horizon"].isin(horizons)]
    models = sorted(df["model"].unique())
    # Rounded far below price precision, so a model that never moves (naive:
    # its median is the last close up to float error) has exactly zero moves.
    moves = df.assign(
        move=np.round(100 * np.log(df["point"] / df["origin_close"]), DECIMALS)
    )
    first = moves[moves["model"] == models[0]]
    realized = first.assign(
        model=REALIZED, move=100 * np.log(first["actual"] / first["origin_close"])
    )
    cube, names, tickers, cube_h, origins = metric_cube(
        pd.concat([moves, realized], ignore_index=True), "move"
    )
    y = cube[:, :, 1:]  # drop metric_cube's leading all-horizon mean

    z = recent_z(bars, window).set_index(["ticker", "session_date"])["z"]
    x = z.reindex(pd.MultiIndex.from_product([tickers, origins])).to_numpy()
    if np.isnan(x).any():
        raise ValueError(f"z needs {window - 1} sessions of bars before each origin")
    x = x.reshape(len(tickers), len(origins))

    counts = block_bootstrap_counts(len(origins), block, reps, seed)
    estimate = _slopes(x, y, np.ones((1, len(origins))))[..., 0]  # (M, S, H)
    boot = _slopes(x, y, counts)  # (M, S, H, B)
    estimate = np.concatenate([estimate.mean(axis=1, keepdims=True), estimate], 1)
    boot = np.concatenate([boot.mean(axis=1, keepdims=True), boot], axis=1)
    alpha = (1 - level) / 2
    lo, hi = np.quantile(boot, [alpha, 1 - alpha], axis=-1)
    rho = _spearman(x, y)
    rho = np.concatenate([rho.mean(axis=1, keepdims=True), rho], axis=1)

    index = pd.MultiIndex.from_product(
        [names, [ALL_TICKERS, *tickers], cube_h[1:]],
        names=["model", "ticker", "horizon"],
    )
    return pd.DataFrame(
        {
            "slope": estimate.ravel(),
            "lo": lo.ravel(),
            "hi": hi.ravel(),
            "spearman": rho.ravel(),
        },
        index=index,
    ).reset_index()
