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
