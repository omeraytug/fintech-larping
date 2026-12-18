"""Deciding each pool company (docs/POOL_SPEC.md §2.2–2.3): the price check
against the filing, the bar and earnings checks from a late listing, and
which companies may be tried again. No network, no database."""

from datetime import date

import pandas as pd
import pytest

from fintech_larper.data import pool_ingest as pi
from tests.factories import raw_earnings_dates, raw_yfinance_history

TODAY = date(2026, 12, 18)


def history(start: date = pi.FETCH_START) -> pd.DataFrame:
    return raw_yfinance_history(start, TODAY, seed=7)


def close_on(raw: pd.DataFrame, day: date = pi.PRICE_DATE) -> float:
    return float(raw.loc[raw.index.date == day, "Close"].iloc[0])


def earnings(start: date = pi.FETCH_START):
    return lambda ticker: raw_earnings_dates(start, TODAY)


def no_earnings_call(ticker):
    raise AssertionError("earnings must not be fetched")


# --- The price check ----------------------------------------------------------


def test_a_matching_price_passes() -> None:
    raw = history()
    out = pi.assess("AAA", raw, close_on(raw) * 1.005, earnings())
    assert out.status == "kept", out.detail
    assert out.yahoo_price == pytest.approx(close_on(raw))


def test_a_price_off_by_more_than_one_percent_fails_before_earnings() -> None:
    raw = history()
    out = pi.assess("AAA", raw, close_on(raw) * 1.02, no_earnings_call)
    assert out.status == "price_check" and "ratio 0.980" in out.detail
    assert out.bars.empty


def test_later_splits_are_multiplied_back() -> None:
    raw = history()
    filing_price = close_on(raw)
    # A 4-for-1 split in 2024: Yahoo divides every earlier close by 4.
    split = raw.index.date == date(2024, 6, 10)
    raw.loc[raw.index.date < date(2024, 6, 10), ["Open", "High", "Low", "Close"]] /= 4
    raw.loc[split, "Stock Splits"] = 4.0
    out = pi.assess("AAA", raw, filing_price, earnings())
    assert out.status == "kept", out.detail
    assert out.yahoo_price == pytest.approx(filing_price)


def test_a_ticker_that_started_trading_after_2021_fails() -> None:
    raw = history(start=date(2025, 3, 3))  # the symbol now names another company
    out = pi.assess("SAIL", raw, 10.0, no_earnings_call)
    assert out.status == "price_check" and "no bar on 2021-12-31" in out.detail


@pytest.mark.parametrize("filing_price", [float("nan"), float("inf"), 0.0, -5.0])
def test_an_unusable_filing_price_never_passes(filing_price) -> None:
    out = pi.assess("AAA", history(), filing_price, no_earnings_call)
    assert out.status == "price_check" and "no usable filing price" in out.detail


def test_no_bars_is_no_data() -> None:
    out = pi.assess("GONE", pd.DataFrame(), 10.0, no_earnings_call)
    assert out.status == "no_data"


# --- Bars and earnings --------------------------------------------------------


def test_kept_rows_are_cut_to_the_stored_range() -> None:
    raw = history()
    out = pi.assess("AAA", raw, close_on(raw), earnings())
    assert out.bars["session_date"].min() == pd.Timestamp("2016-01-04")
    assert out.bars["session_date"].max() == pd.Timestamp(pi.EVAL_END)
    assert out.events["session_date"].min() >= pd.Timestamp("2014-01-01")
    assert out.events["session_date"].max() <= pd.Timestamp(pi.EVAL_END)
    assert out.first_bar == date(2014, 1, 2)


def test_a_stock_listed_after_2016_is_checked_from_its_first_bar() -> None:
    listed = date(2018, 5, 1)
    raw = history(start=listed)
    out = pi.assess("NEW", raw, close_on(raw), earnings(start=listed))
    assert out.status == "kept", out.detail
    assert out.first_bar == listed


def test_missing_sessions_lose_the_stock() -> None:
    raw = history()
    raw = raw[raw.index.date != date(2019, 3, 5)]
    out = pi.assess("AAA", raw, close_on(raw), no_earnings_call)
    assert out.status == "bars" and "missing_sessions" in out.detail


def test_a_stock_that_stopped_trading_before_the_end_is_lost() -> None:
    raw = history()
    raw = raw[raw.index.date < date(2025, 6, 2)]
    out = pi.assess("AAA", raw, close_on(raw), no_earnings_call)
    assert out.status == "bars"


def test_a_missed_quarter_loses_the_stock() -> None:
    raw = history()

    def gappy(ticker):
        events = raw_earnings_dates(pi.FETCH_START, TODAY)
        return events.drop(events.index[10])

    out = pi.assess("AAA", raw, close_on(raw), gappy)
    assert out.status == "earnings" and "earnings_gaps" in out.detail
    assert out.bars.empty and out.events.empty


# --- Which companies are tried ------------------------------------------------


def tickers(*rows) -> pd.DataFrame:
    return pd.DataFrame(
        rows, columns=["isin", "name", "stratum", "ticker", "source", "note"]
    )


def attempts(*rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["isin", "ticker", "source", "status"])


NONE = attempts()


def test_tried_companies_are_skipped() -> None:
    t = tickers(
        ("I1", "A", "large", "AAA", "openfigi-isin", ""),
        ("I2", "B", "mid", "BBB", "override", "x"),
    )
    done = attempts(("I1", "AAA", "openfigi-isin", "no_data"))
    assert list(pi.to_attempt(t, done)["isin"]) == ["I2"]
    assert list(pi.to_attempt(t, NONE)["isin"]) == ["I1", "I2"]


def test_a_failed_hand_set_ticker_may_be_corrected_once() -> None:
    t = tickers(("I1", "A", "large", "NEW", "override", "corrected"))
    first = attempts(("I1", "OLD", "override", "price_check"))
    assert list(pi.to_attempt(t, first)["ticker"]) == ["NEW"]
    second = attempts(
        ("I1", "OLD", "override", "price_check"),
        ("I1", "MID", "override", "price_check"),
    )
    with pytest.raises(ValueError, match="cannot be tried again"):
        pi.to_attempt(t, second)


@pytest.mark.parametrize(
    "source, status",
    [("openfigi-isin", "price_check"), ("override", "no_data"), ("override", "kept")],
)
def test_nothing_else_is_tried_again(source, status) -> None:
    t = tickers(("I1", "A", "large", "NEW", "override", "x"))
    with pytest.raises(ValueError, match="cannot be tried again"):
        pi.to_attempt(t, attempts(("I1", "OLD", source, status)))


def test_a_company_without_a_ticker_is_refused() -> None:
    t = tickers(("I1", "A", "large", "", "unresolved", ""))
    with pytest.raises(ValueError, match="without a ticker"):
        pi.to_attempt(t, NONE)
