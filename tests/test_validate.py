from datetime import date

import pandas as pd
import pytest

from fintech_larper.data.validate import validate_bars
from tests.factories import bars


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
