import pandas as pd

from fintech_larper.calendar import xnys_sessions
from fintech_larper.config import EVAL_END, HISTORY_START, SYMBOLS, TICKERS, TRAIN_END


def test_basket_matches_decision_1() -> None:
    assert SYMBOLS == ("NVDA", "FDS", "XOM", "HAE", "JJSF")
    assert sorted(t.size for t in TICKERS) == ["large", "large", "mid", "mid", "small"]


def test_date_boundaries_are_ordered() -> None:
    assert HISTORY_START < TRAIN_END < EVAL_END


def test_xnys_excludes_holidays_and_special_closures() -> None:
    sessions = xnys_sessions("2024-07-01", "2024-07-08")
    assert pd.Timestamp("2024-07-04") not in sessions  # Independence Day
    assert pd.Timestamp("2024-07-05") in sessions
    # National day of mourning for President Carter.
    assert pd.Timestamp("2025-01-09") not in xnys_sessions("2025-01-06", "2025-01-10")


def test_eval_end_is_a_session() -> None:
    assert pd.Timestamp(EVAL_END) in xnys_sessions(EVAL_END, EVAL_END)
