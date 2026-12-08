import pandas as pd
import pytest

from fintech_larper.calendar import reaction_sessions, xnys_sessions
from fintech_larper.config import (
    EARNINGS_START,
    EVAL_END,
    HISTORY_START,
    SYMBOLS,
    TICKERS,
    TRAIN_END,
)


def test_basket_matches_decision_1() -> None:
    assert SYMBOLS == ("NVDA", "FDS", "XOM", "HAE", "JJSF")
    assert sorted(t.size for t in TICKERS) == ["large", "large", "mid", "mid", "small"]


def test_date_boundaries_are_ordered() -> None:
    assert EARNINGS_START < HISTORY_START < TRAIN_END < EVAL_END


def test_xnys_excludes_holidays_and_special_closures() -> None:
    sessions = xnys_sessions("2024-07-01", "2024-07-08")
    assert pd.Timestamp("2024-07-04") not in sessions  # Independence Day
    assert pd.Timestamp("2024-07-05") in sessions
    # National day of mourning for President Carter.
    assert pd.Timestamp("2025-01-09") not in xnys_sessions("2025-01-06", "2025-01-10")


def test_eval_end_is_a_session() -> None:
    assert pd.Timestamp(EVAL_END) in xnys_sessions(EVAL_END, EVAL_END)


@pytest.mark.parametrize(
    ("release", "session"),
    [
        ("2024-11-27 07:00", "2024-11-27"),  # before the open
        ("2024-11-27 15:59", "2024-11-27"),  # during the session
        ("2024-11-27 16:00", "2024-11-29"),  # at the close; Thanksgiving next
        ("2024-11-29 13:00", "2024-12-02"),  # at an early (1 pm) close
        ("2024-11-29 12:59", "2024-11-29"),
        ("2024-11-30 10:00", "2024-12-02"),  # Saturday
        ("2024-12-02 01:00", "2024-12-02"),  # overnight
    ],
)
def test_reaction_session(release: str, session: str) -> None:
    released = pd.DatetimeIndex([release]).tz_localize("America/New_York")
    assert reaction_sessions(released)[0] == pd.Timestamp(session)


def test_reaction_session_uses_the_instant_not_the_utc_date() -> None:
    # 21:00 New York is 02:00 UTC the next day: still after that day's close.
    released = pd.DatetimeIndex(["2024-12-03 02:00"]).tz_localize("UTC")
    assert reaction_sessions(released)[0] == pd.Timestamp("2024-12-03")


def test_reaction_session_needs_a_timezone() -> None:
    with pytest.raises(ValueError, match="timezone"):
        reaction_sessions(pd.DatetimeIndex(["2024-12-02 07:00"]))
