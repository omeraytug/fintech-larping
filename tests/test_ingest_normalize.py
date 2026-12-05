from datetime import date

import pandas as pd
import pytest

from fintech_larper.data.ingest import BAR_COLUMNS, expected_range, normalize_history
from tests.factories import raw_yfinance_history


def test_normalize_columns_and_dates() -> None:
    raw = raw_yfinance_history(date(2024, 1, 2), date(2024, 1, 9))
    df = normalize_history(raw, "NVDA")

    assert list(df.columns) == BAR_COLUMNS
    assert (df["ticker"] == "NVDA").all()
    assert df["session_date"].dt.tz is None
    assert list(df["session_date"].dt.strftime("%Y-%m-%d")) == [
        "2024-01-02",
        "2024-01-03",
        "2024-01-04",
        "2024-01-05",
        "2024-01-08",
    ]
    assert df["close"].tolist() == raw["Close"].tolist()
    assert df["adj_close"].tolist() == raw["Adj Close"].tolist()


def test_normalize_uses_new_york_date_not_utc() -> None:
    # A New York midnight timestamp is 05:00 UTC; the session date must not shift.
    raw = raw_yfinance_history(date(2024, 1, 2), date(2024, 1, 3))
    raw.index = raw.index.tz_convert("UTC")
    df = normalize_history(raw, "XOM")
    assert df["session_date"].iloc[0] == pd.Timestamp("2024-01-02")


def test_normalize_empty() -> None:
    assert normalize_history(pd.DataFrame(), "XOM").empty


def test_normalize_missing_column_raises() -> None:
    raw = raw_yfinance_history(date(2024, 1, 2), date(2024, 1, 9)).drop(
        columns=["Adj Close"]
    )
    with pytest.raises(ValueError, match="Adj Close"):
        normalize_history(raw, "XOM")


def test_expected_range_skips_holidays_and_excludes_end() -> None:
    # 2024-01-01 is a holiday; 2024-01-08 (the exclusive end) is a Monday session.
    assert expected_range(date(2024, 1, 1), date(2024, 1, 8)) == (
        date(2024, 1, 2),
        date(2024, 1, 5),
    )


def test_expected_range_without_sessions_raises() -> None:
    with pytest.raises(ValueError):
        expected_range(date(2024, 1, 6), date(2024, 1, 8))  # weekend only
