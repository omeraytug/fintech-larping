"""NYSE (XNYS) trading-session calendar."""

from datetime import date
from functools import lru_cache

import exchange_calendars as xcals
import pandas as pd


@lru_cache
def _xnys() -> xcals.ExchangeCalendar:
    return xcals.get_calendar("XNYS", start="2010-01-01")


def xnys_sessions(start: date | str, end: date | str) -> pd.DatetimeIndex:
    """Return NYSE trading sessions in [start, end], inclusive, tz-naive."""
    return _xnys().sessions_in_range(pd.Timestamp(start), pd.Timestamp(end))


def next_sessions(after: date | str, count: int) -> pd.DatetimeIndex:
    """The `count` NYSE sessions after `after` (exclusive), tz-naive.

    This is the exchange's published schedule, known in advance; it carries
    no price information. Models that need future dates (e.g. Kronos's
    calendar features) take them from here, never from the data.
    """
    if count < 1:
        raise ValueError("count must be >= 1")
    start = pd.Timestamp(after) + pd.Timedelta(days=1)
    sessions = _xnys().sessions_in_range(
        start, start + pd.Timedelta(days=3 * count + 10)
    )
    if len(sessions) < count:
        raise ValueError(f"calendar ends before {count} sessions after {after}")
    return sessions[:count]
