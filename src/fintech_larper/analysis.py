"""Reusable analysis helpers for EDA and, later, evaluation.

All functions take the long `load_bars()` layout or a wide frame indexed by
session_date with one column per ticker.
"""

from collections.abc import Iterable

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def to_wide(bars: pd.DataFrame, column: str = "close") -> pd.DataFrame:
    """Long bars -> wide frame (index: session_date, columns: ticker)."""
    wide = bars.pivot(index="session_date", columns="ticker", values=column)
    wide.columns.name = None
    return wide.sort_index()


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily log returns of a wide price frame; the first row is dropped."""
    return np.log(prices).diff().iloc[1:]


def return_summary(returns: pd.DataFrame) -> pd.DataFrame:
    """Per-ticker distribution summary of daily log returns."""
    std = returns.std()
    return pd.DataFrame(
        {
            "days": returns.count(),
            "mean_daily_%": returns.mean() * 100,
            "ann_vol_%": std * np.sqrt(TRADING_DAYS_PER_YEAR) * 100,
            "skew": returns.skew(),
            "excess_kurtosis": returns.kurt(),
            "worst_day_%": returns.min() * 100,
            "best_day_%": returns.max() * 100,
            # Under a normal distribution ~0.27% of days exceed 3 sigma.
            "beyond_3sigma_%": (returns.abs() > 3 * std).mean() * 100,
        }
    )


def rolling_volatility(returns: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Annualized rolling volatility in percent."""
    return returns.rolling(window).std() * np.sqrt(TRADING_DAYS_PER_YEAR) * 100


def naive_errors(prices: pd.DataFrame, horizons: Iterable[int]) -> pd.DataFrame:
    """Errors of the naive forecast P_hat(t+h) = P(t) at every origin t.

    Returns a long frame with columns: origin, ticker, horizon, abs_error
    (price units), abs_pct_error (% of the origin price), and log_error
    (log P(t+h) - log P(t)). Pairs whose target falls outside the data are
    dropped.
    """
    frames = []
    for h in horizons:
        target = prices.shift(-h)
        diff = (target - prices).stack().rename("error")
        log_err = (np.log(target) - np.log(prices)).stack().rename("log_error")
        origin = prices.stack().rename("origin_price")
        df = pd.concat([diff, log_err, origin], axis=1).dropna()
        df.index.names = ["origin", "ticker"]
        df = df.reset_index()
        df["horizon"] = h
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    out["abs_error"] = out["error"].abs()
    out["abs_pct_error"] = out["abs_error"] / out["origin_price"] * 100
    return out[
        ["origin", "ticker", "horizon", "abs_error", "abs_pct_error", "log_error"]
    ]
