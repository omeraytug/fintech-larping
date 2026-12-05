"""Synthetic market data for tests."""

from datetime import date, timedelta

import numpy as np
import pandas as pd

from fintech_larper.calendar import xnys_sessions


def raw_yfinance_history(
    start: date, end: date, base_price: float = 100.0, seed: int = 0
) -> pd.DataFrame:
    """A frame shaped like `yf.Ticker(...).history(auto_adjust=False, actions=True)`.

    Covers XNYS sessions in [start, end), with a tz-aware New York index.
    """
    sessions = xnys_sessions(start, end - timedelta(days=1))
    rng = np.random.default_rng(seed)
    close = base_price * np.exp(np.cumsum(rng.normal(0, 0.01, len(sessions))))
    open_ = close * (1 + rng.normal(0, 0.003, len(sessions)))
    high = np.maximum(open_, close) * 1.01
    low = np.minimum(open_, close) * 0.99
    index = pd.DatetimeIndex(sessions, name="Date").tz_localize("America/New_York")
    return pd.DataFrame(
        {
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Adj Close": close * 0.98,
            "Volume": rng.integers(1_000_000, 5_000_000, len(sessions)),
            "Dividends": 0.0,
            "Stock Splits": 0.0,
        },
        index=index,
    )


def bars(start: date = date(2024, 1, 2), end: date = date(2024, 2, 1)) -> pd.DataFrame:
    """A valid normalized bars frame (the `daily_bars` layout)."""
    from fintech_larper.data.ingest import normalize_history

    return normalize_history(raw_yfinance_history(start, end), "TEST")


def stock_frame(
    start: date = date(2024, 1, 2), end: date = date(2024, 7, 1), seed: int = 0
) -> pd.DataFrame:
    """One stock's OHLC history indexed by session_date (the model input)."""
    from fintech_larper.data.ingest import normalize_history

    df = normalize_history(raw_yfinance_history(start, end, seed=seed), "TEST")
    return df.set_index("session_date")[["open", "high", "low", "close"]]
