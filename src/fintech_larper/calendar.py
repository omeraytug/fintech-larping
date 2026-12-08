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


def reaction_sessions(releases: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The first NYSE session whose close is after each release time.

    A release before or during a session counts on that session; one at or
    after the close (including early closes), or on a non-session day, counts
    on the next session: the first session whose prices can reflect it.
    """
    if releases.tz is None:
        raise ValueError("release times must be timezone-aware")
    closes = pd.DatetimeIndex(_xnys().closes)
    releases = releases.tz_convert("UTC")
    if len(releases) and releases.min() < _xnys().opens.iloc[0]:
        raise ValueError("a release time is before the calendar starts")
    position = closes.searchsorted(releases, side="right")
    if (position == len(closes)).any():
        raise ValueError("a release time is after the calendar ends")
    return pd.DatetimeIndex(_xnys().closes.index[position])
