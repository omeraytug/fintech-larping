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


def releases(*sessions) -> pd.DataFrame:
    """A Yahoo earnings frame with one release after the close on each
    session (newest first, as Yahoo gives them)."""
    index = pd.DatetimeIndex(
        [pd.Timestamp(d) + pd.Timedelta(hours=16) for d in sessions]
    ).tz_localize("America/New_York")
    return pd.DataFrame({"EPS Estimate": 1.0}, index=index).iloc[::-1]


def quarterly(gap_at: int | None = None, gap: int = 63) -> list:
    """Release sessions every 63 sessions from 2014, one gap changed."""
    from fintech_larper.calendar import xnys_sessions

    sessions = xnys_sessions(date(2014, 1, 2), date(2026, 10, 2))
    positions, at = [], 0
    while at < len(sessions):
        positions.append(at)
        at += gap if len(positions) - 1 == gap_at else 63
    return [sessions[i].date() for i in positions]


@pytest.mark.parametrize(
    "gap, status",
    [(38, "kept"), (100, "kept"), (34, "earnings"), (126, "earnings")],
)
def test_the_pools_gap_rule(gap, status) -> None:
    # A 38-session gap (Signet's March-to-May) and a 100-session one (a late
    # full-year report) are real calendars; under 35 is an extra event and
    # 126 a missing quarter.
    raw = history()
    events = releases(*quarterly(gap_at=10, gap=gap))
    out = pi.assess("AAA", raw, close_on(raw), lambda t: events)
    assert out.status == status, out.detail


def test_two_releases_on_one_session_are_one_event() -> None:
    raw = history()
    sessions = quarterly()
    events = pd.concat([releases(*sessions), releases(sessions[20])])
    events.index = events.index.where(
        ~events.index.duplicated(), events.index + pd.Timedelta(hours=1)
    )
    out = pi.assess("AAA", raw, close_on(raw), lambda t: events)
    assert out.status == "kept", out.detail
    assert len(out.events) == len(sessions)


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
    table = pd.DataFrame(rows, columns=["isin", "ticker", "source", "status"])
    return table.assign(detail="", earlier=None)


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


def lost_on_earnings(detail: str, earlier=None) -> pd.DataFrame:
    table = attempts(("I1", "AAA", "openfigi-isin", "earnings"))
    return table.assign(detail=detail, earlier=earlier)


GAPS = "earnings_gaps: 1 gap(s) between events outside 42-84 sessions (e.g. 2014-05-22)"
DUPLICATES = "duplicate_dates: 2 row(s) share a session date (e.g. 2020-03-17)"
COVERAGE = "earnings_coverage: 1418 session(s) before the first event"
T = tickers(("I1", "A", "large", "AAA", "openfigi-isin", ""))


@pytest.mark.parametrize("detail", [GAPS, f"{DUPLICATES}; {GAPS}"])
def test_a_company_lost_on_gaps_alone_is_decided_once_more(detail) -> None:
    out = pi.to_attempt(T, lost_on_earnings(detail))
    assert list(out["isin"]) == ["I1"]
    assert out["earlier"].iloc[0] == f"earnings: {detail}"


@pytest.mark.parametrize(
    "detail, earlier",
    [
        (f"{GAPS}; {COVERAGE}", None),  # coverage still fails
        (COVERAGE, None),
        (GAPS, "earnings: already decided again"),
    ],
)
def test_no_other_earnings_loss_is_decided_again(detail, earlier) -> None:
    assert pi.to_attempt(T, lost_on_earnings(detail, earlier)).empty


def test_failed_checks_reads_the_check_names() -> None:
    assert pi.failed_checks(f"{DUPLICATES}; {GAPS}") == {
        "duplicate_dates",
        "earnings_gaps",
    }
    assert pi.failed_checks("") == set()
