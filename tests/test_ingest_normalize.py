from datetime import date

import pandas as pd
import pytest

from fintech_larper.data.ingest import (
    BAR_COLUMNS,
    EARNINGS_COLUMNS,
    MARKET_COLUMNS,
    expected_range,
    normalize_earnings,
    normalize_history,
    normalize_market,
)
from tests.factories import raw_earnings_dates, raw_yfinance_history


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


def test_normalize_market_keeps_prices_only() -> None:
    raw = raw_yfinance_history(date(2024, 1, 2), date(2024, 1, 9))
    df = normalize_market(raw, "^GSPC")

    assert list(df.columns) == MARKET_COLUMNS
    assert (df["symbol"] == "^GSPC").all()
    assert df["close"].tolist() == raw["Close"].tolist()


def test_normalize_market_drops_non_nyse_days() -> None:
    # Cboe published VIX on Memorial Day 2026; the NYSE was closed.
    # Yahoo indexes ^VIX in Chicago time.
    raw = raw_yfinance_history(date(2026, 5, 22), date(2026, 5, 27))
    raw.index = raw.index.tz_localize(None).tz_localize("America/Chicago")
    extra = raw.iloc[[0]].copy()
    extra.index = pd.DatetimeIndex(["2026-05-25"]).tz_localize("America/Chicago")
    df = normalize_market(pd.concat([raw, extra]), "^VIX")

    assert list(df["session_date"].dt.strftime("%Y-%m-%d")) == [
        "2026-05-22",
        "2026-05-26",
    ]


def test_normalize_market_missing_column_raises() -> None:
    raw = raw_yfinance_history(date(2024, 1, 2), date(2024, 1, 9)).drop(columns=["Low"])
    with pytest.raises(ValueError, match="Low"):
        normalize_market(raw, "^VIX")


def test_normalize_earnings_keeps_past_timing_only() -> None:
    raw = raw_earnings_dates(date(2023, 1, 3), date(2024, 12, 31))
    df = normalize_earnings(raw, "NVDA", date(2023, 6, 1), date(2024, 6, 1))

    assert list(df.columns) == EARNINGS_COLUMNS  # EPS columns are dropped
    assert (df["ticker"] == "NVDA").all()
    local = df["release_time"].dt.tz_convert("America/New_York")
    assert local.min() >= pd.Timestamp("2023-06-01", tz="America/New_York")
    assert local.max() < pd.Timestamp("2024-06-01", tz="America/New_York")
    assert str(df["release_time"].dt.tz) == "UTC"
    # 16:00 releases count on the next session.
    expected = [s.date() for s in local.dt.normalize()]
    assert all(d.date() > e for d, e in zip(df["session_date"], expected))
    assert df["session_date"].is_monotonic_increasing


def test_normalize_earnings_drops_scheduled_releases() -> None:
    raw = raw_earnings_dates(date(2024, 1, 2), date(2024, 12, 31))
    df = normalize_earnings(raw, "XOM", date(2024, 1, 1), date(2024, 7, 1))
    assert len(df) == len(raw[raw.index < pd.Timestamp("2024-07-01", tz="UTC")])


def test_normalize_earnings_empty() -> None:
    assert normalize_earnings(None, "XOM", date(2024, 1, 1), date(2025, 1, 1)).empty
    empty = normalize_earnings(
        pd.DataFrame(), "XOM", date(2024, 1, 1), date(2025, 1, 1)
    )
    assert list(empty.columns) == EARNINGS_COLUMNS


def test_normalize_earnings_needs_timezone() -> None:
    raw = raw_earnings_dates(date(2024, 1, 2), date(2024, 12, 31))
    raw.index = raw.index.tz_localize(None)
    with pytest.raises(ValueError, match="timezone"):
        normalize_earnings(raw, "XOM", date(2024, 1, 1), date(2025, 1, 1))
