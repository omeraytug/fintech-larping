"""Forecast metrics (V1 experiment spec §5).

Everything is computed in **log space ×100** relative to the origin close, so
errors are scale-free and read roughly as percentages:

    e   = 100 · ln(ŷ / y)      point error (> 0 means over-forecast)
    z   = 100 · ln(y / P_t)    realized h-session log return
    q_τ = 100 · ln(q̂_τ / P_t)  forecast quantile in the same space

`score()` turns forecasts joined with actuals into one row of per-forecast
scores; `summarize()` averages them per model × ticker × horizon. Relative
(skill) metrics and their bootstrap intervals live in `bootstrap.py`.
"""

import numpy as np
import pandas as pd

from fintech_larper.config import QUANTILES

TAUS = np.asarray(QUANTILES)
QUANTILE_COLUMNS = [f"q{q:g}" for q in QUANTILES]  # q0.025 ... q0.975

# Central intervals: level -> (lower τ, upper τ).
INTERVALS: dict[int, tuple[float, float]] = {
    50: (0.25, 0.75),
    80: (0.1, 0.9),
    90: (0.05, 0.95),
    95: (0.025, 0.975),
}
WIDTH_LEVELS = (80, 95)  # spec §5.2: width and Winkler at 80% and 95%

# Pseudo-horizon for "averaged over h = 1 … 20" in summaries.
ALL_HORIZONS = 0

KEYS = ["model", "ticker", "origin_date", "horizon", "target_date"]


# --- Elementary metrics (numpy, vectorised over forecasts) --------------------


def to_log_space(values: np.ndarray, origin_close: np.ndarray | float) -> np.ndarray:
    """100 · ln(values / P_t). Broadcasts a (n,) origin close over (n, k)."""
    origin = np.asarray(origin_close, dtype=float)
    if np.ndim(values) == 2 and origin.ndim == 1:
        origin = origin[:, None]
    return 100 * np.log(np.asarray(values, dtype=float) / origin)


def pinball(z: np.ndarray, q: np.ndarray, taus: np.ndarray = TAUS) -> np.ndarray:
    """Pinball (quantile) loss per forecast and τ: (1{z < q_τ} − τ)(q_τ − z).

    `z` has shape (n,), `q` (n, k), `taus` (k,). Returns (n, k).
    """
    z = np.asarray(z, dtype=float)[:, None]
    q = np.asarray(q, dtype=float)
    return ((z < q).astype(float) - taus) * (q - z)


def crps_from_quantiles(
    z: np.ndarray, q: np.ndarray, taus: np.ndarray = TAUS
) -> np.ndarray:
    """Quantile approximation of CRPS: (2/K) · Σ_τ pinball_τ. Shape (n,)."""
    return 2 * pinball(z, q, taus).mean(axis=1)


def inside(z: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """1.0 where lo ≤ z ≤ hi, else 0.0."""
    return ((z >= lo) & (z <= hi)).astype(float)


def winkler(z: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float) -> np.ndarray:
    """Winkler (interval) score of a central (1 − α) interval; lower is better."""
    below = (lo - z) * (z < lo)
    above = (z - hi) * (z > hi)
    return (hi - lo) + (2 / alpha) * (below + above)


# --- Per-forecast scores -----------------------------------------------------


def score(df: pd.DataFrame) -> pd.DataFrame:
    """Score every forecast row.

    `df` needs `model, ticker, origin_date, horizon, target_date, point,
    origin_close, actual` and the quantile columns `QUANTILE_COLUMNS` (in price units).
    Returns the key columns plus one column per metric; averaging a column
    over rows gives the metric of spec §5 (RMSE: take √ of mean `sq_err`).
    """
    origin = df["origin_close"].to_numpy(dtype=float)
    actual = df["actual"].to_numpy(dtype=float)
    point = df["point"].to_numpy(dtype=float)
    q_price = df[QUANTILE_COLUMNS].to_numpy(dtype=float)

    e = 100 * np.log(point / actual)
    z = to_log_space(actual, origin)
    q = to_log_space(q_price, origin)
    col = {tau: q[:, i] for i, tau in enumerate(QUANTILES)}

    out = {
        "err": e,
        "abs_err": np.abs(e),
        "sq_err": e**2,
        "abs_err_usd": np.abs(point - actual),
        "sq_err_usd": (point - actual) ** 2,
        "crps": crps_from_quantiles(z, q),
    }
    for level, (lo, hi) in INTERVALS.items():
        out[f"cover_{level}"] = inside(z, col[lo], col[hi])
    out["below_lo95"] = (z < col[0.025]).astype(float)
    out["above_hi95"] = (z > col[0.975]).astype(float)
    for level in WIDTH_LEVELS:
        lo, hi = INTERVALS[level]
        out[f"width_{level}"] = col[hi] - col[lo]
        out[f"winkler_{level}"] = winkler(z, col[lo], col[hi], 1 - level / 100)
    for i, tau in enumerate(QUANTILES):
        out[f"le_q{tau:g}"] = (z <= q[:, i]).astype(float)

    scored = pd.DataFrame(out, index=df.index)
    return pd.concat([df[KEYS], scored], axis=1)


SCORE_COLUMNS = [
    "err",
    "abs_err",
    "sq_err",
    "abs_err_usd",
    "sq_err_usd",
    "crps",
    *(f"cover_{lv}" for lv in INTERVALS),
    "below_lo95",
    "above_hi95",
    *(c for lv in WIDTH_LEVELS for c in (f"width_{lv}", f"winkler_{lv}")),
    *(f"le_q{tau:g}" for tau in QUANTILES),
]


def summarize(scored: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Mean of every score per group, with readable metric names.

    Default groups: model × ticker × horizon, plus `horizon = ALL_HORIZONS`
    rows that average over h = 1 … 20. Squared errors become RMSE.
    """
    by = by or ["model", "ticker", "horizon"]
    means = scored.groupby(by, sort=True)[SCORE_COLUMNS].mean()
    if "horizon" in by:
        rest = [c for c in by if c != "horizon"]
        pooled = scored.groupby(rest, sort=True)[SCORE_COLUMNS].mean()
        pooled["horizon"] = ALL_HORIZONS
        pooled = pooled.set_index("horizon", append=True).reorder_levels(by)
        means = pd.concat([pooled, means]).sort_index()

    means = means.rename(
        columns={"err": "bias", "abs_err": "mae", "abs_err_usd": "mae_usd"}
    )
    means["rmse"] = np.sqrt(means.pop("sq_err"))
    means["rmse_usd"] = np.sqrt(means.pop("sq_err_usd"))
    return means
