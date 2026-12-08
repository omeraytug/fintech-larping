from datetime import date

import pandas as pd
import pytest

from fintech_larper.data.ingest import normalize_earnings, normalize_market
from fintech_larper.data.validate import (
    validate_bars,
    validate_earnings,
    validate_market,
)
from tests.factories import bars, raw_earnings_dates, raw_yfinance_history


def checks(df: pd.DataFrame, **kwargs) -> set[str]:
    return {issue.check for issue in validate_bars(df, "TEST", **kwargs).issues}


def test_valid_bars_pass() -> None:
    report = validate_bars(bars(), "TEST")
    assert report.ok, report.summary()


def test_empty_frame() -> None:
    assert checks(bars().iloc[0:0]) == {"empty"}


def test_missing_values() -> None:
    df = bars()
    df.loc[3, "close"] = float("nan")
    assert checks(df) == {"missing_values"}


def test_duplicate_dates() -> None:
    df = bars()
    df = pd.concat([df, df.iloc[[5]]], ignore_index=True)
    assert checks(df) == {"duplicate_dates"}


@pytest.mark.parametrize("column", ["open", "close", "adj_close"])
def test_non_positive_prices(column: str) -> None:
    df = bars()
    df.loc[2, column] = 0.0
    assert "non_positive_prices" in checks(df)


def test_negative_volume() -> None:
    df = bars()
    df.loc[1, "volume"] = -5
    assert checks(df) == {"negative_volume"}


def test_high_below_close() -> None:
    df = bars()
    df.loc[4, "high"] = df.loc[4, "close"] - 1
    assert checks(df) == {"high_low_consistency"}


def test_low_above_open() -> None:
    df = bars()
    df.loc[4, "low"] = df.loc[4, "open"] + 1
    assert checks(df) == {"high_low_consistency"}


def test_interior_missing_session() -> None:
    df = bars().drop(index=7).reset_index(drop=True)
    report = validate_bars(df, "TEST")
    assert {i.check for i in report.issues} == {"missing_sessions"}
    assert len(report.issues[0].dates) == 1


def test_truncated_history_detected_with_expected_range() -> None:
    df = bars()
    df = df[df["session_date"] >= "2024-01-10"]
    assert checks(df) == set()
    assert checks(df, expected_start=date(2024, 1, 2)) == {"missing_sessions"}


def test_weekend_row_is_flagged() -> None:
    df = bars()
    weekend = df.iloc[[0]].assign(session_date=pd.Timestamp("2024-01-06"))  # Saturday
    df = pd.concat([df, weekend]).sort_values("session_date", ignore_index=True)
    assert checks(df) == {"non_session_dates"}


def test_summary_mentions_failing_check() -> None:
    df = bars()
    df.loc[1, "volume"] = -5
    summary = validate_bars(df, "TEST").summary()
    assert "negative_volume" in summary
    assert "2024-01-03" in summary


def market(start: date = date(2024, 1, 2), end: date = date(2024, 2, 1)):
    return normalize_market(raw_yfinance_history(start, end), "^GSPC")


def test_valid_market_passes() -> None:
    assert validate_market(market(), "^GSPC").ok


def test_market_checks_prices_and_sessions() -> None:
    df = market()
    df.loc[2, "close"] = df.loc[2, "high"] * 2
    df = df.drop(index=5)
    report = validate_market(df, "^GSPC")
    assert {i.check for i in report.issues} == {
        "high_low_consistency",
        "missing_sessions",
    }


START, END, LAST = date(2022, 1, 3), date(2024, 12, 31), date(2024, 12, 30)


def earnings(**kwargs):
    raw = raw_earnings_dates(START, END, **kwargs)
    return normalize_earnings(raw, "NVDA", START, END)


def earnings_checks(df: pd.DataFrame, start=START, end=LAST) -> set[str]:
    return {i.check for i in validate_earnings(df, "NVDA", start, end).issues}


def test_valid_earnings_pass() -> None:
    report = validate_earnings(earnings(), "NVDA", START, LAST)
    assert report.ok, report.summary()
    assert report.ticker == "NVDA earnings"


def test_missing_earnings_event_is_a_gap() -> None:
    assert earnings_checks(earnings().drop(index=4)) == {"earnings_gaps"}


def test_extra_earnings_event_is_a_gap() -> None:
    df = earnings()
    extra = df.iloc[[4]].assign(session_date=df["session_date"][4] + pd.Timedelta("7D"))
    assert earnings_checks(pd.concat([df, extra])) == {"earnings_gaps"}


def test_duplicate_earnings_event() -> None:
    df = earnings()
    assert "duplicate_dates" in earnings_checks(pd.concat([df, df.iloc[[3]]]))


def test_truncated_earnings_history() -> None:
    assert earnings_checks(earnings(), start=date(2021, 1, 4)) == {"earnings_coverage"}
    assert earnings_checks(earnings().iloc[:-2]) == {"earnings_coverage"}


def test_empty_earnings() -> None:
    assert earnings_checks(earnings().iloc[:0]) == {"empty"}


def test_last_release_after_the_final_close_is_covered() -> None:
    # Released after the close on LAST, the event maps to the next session.
    df = earnings()
    late = pd.Timestamp("2024-12-30 16:30", tz="America/New_York")
    df = pd.concat(
        [
            df,
            normalize_earnings(
                pd.DataFrame(index=pd.DatetimeIndex([late])), "NVDA", START, END
            ),
        ],
        ignore_index=True,
    )
    assert df["session_date"].max() > pd.Timestamp(LAST)
    assert "earnings_coverage" not in earnings_checks(df)


def test_two_releases_on_one_reaction_session_are_duplicates() -> None:
    # Friday after the close and Saturday both first reach Monday's prices.
    times = pd.DatetimeIndex(["2024-03-01 16:30", "2024-03-02 09:00"])
    raw = pd.DataFrame(index=times.tz_localize("America/New_York"))
    df = normalize_earnings(raw, "NVDA", START, END)
    assert set(df["session_date"]) == {pd.Timestamp("2024-03-04")}
    assert "duplicate_dates" in earnings_checks(df)
