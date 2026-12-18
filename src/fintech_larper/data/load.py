"""Read path for ML code. Models and evaluation load data only through here."""

from collections.abc import Sequence
from datetime import date

import pandas as pd
from sqlalchemy import Engine, Table, select

from fintech_larper.data.schema import (
    daily_bars,
    earnings_events,
    market_bars,
    pool_daily_bars,
    pool_earnings_events,
)

DATA_COLUMNS = (
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "dividends",
    "stock_splits",
)
MARKET_DATA_COLUMNS = ("open", "high", "low", "close")


def _load(
    engine: Engine,
    table: Table,
    key: str,
    keys: Sequence[str] | None,
    start: date | None,
    end: date | None,
    columns: Sequence[str],
) -> pd.DataFrame:
    """Rows of `table` sorted by (key, session_date); dates inclusive."""
    query = select(
        table.c[key], table.c.session_date, *(table.c[c] for c in columns)
    ).order_by(table.c[key], table.c.session_date)
    if keys is not None:
        query = query.where(table.c[key].in_(list(keys)))
    if start is not None:
        query = query.where(table.c.session_date >= start)
    if end is not None:
        query = query.where(table.c.session_date <= end)

    with engine.connect() as conn:
        df = pd.read_sql(query, conn)
    df["session_date"] = pd.to_datetime(df["session_date"])
    return df


def load_bars(
    engine: Engine,
    tickers: Sequence[str] | None = None,
    start: date | None = None,
    end: date | None = None,
    columns: Sequence[str] = DATA_COLUMNS,
    table: Table = daily_bars,
) -> pd.DataFrame:
    """Load daily bars as a long frame sorted by (ticker, session_date).

    `start` and `end` are inclusive. `session_date` is a tz-naive Timestamp.
    """
    unknown = set(columns) - set(DATA_COLUMNS)
    if unknown:
        raise ValueError(f"Unknown columns: {sorted(unknown)}")
    return _load(engine, table, "ticker", tickers, start, end, columns)


def load_pool_bars(
    engine: Engine, start: date | None = None, end: date | None = None
) -> pd.DataFrame:
    """The pool's daily bars (docs/POOL_SPEC.md §2.3), as `load_bars`."""
    return load_bars(engine, start=start, end=end, table=pool_daily_bars)


def load_market(
    engine: Engine,
    symbols: Sequence[str] | None = None,
    start: date | None = None,
    end: date | None = None,
) -> pd.DataFrame:
    """Market series (OHLC) sorted by (symbol, session_date); dates inclusive."""
    return _load(
        engine, market_bars, "symbol", symbols, start, end, MARKET_DATA_COLUMNS
    )


def load_earnings(
    engine: Engine,
    tickers: Sequence[str] | None = None,
    start: date | None = None,
    end: date | None = None,
    table: Table = earnings_events,
) -> pd.DataFrame:
    """Earnings events sorted by (ticker, session_date).

    `start` and `end` are inclusive and apply to `session_date`, the first
    session that can reflect the release. `release_time` is in UTC.
    """
    df = _load(engine, table, "ticker", tickers, start, end, ["release_time"])
    df["release_time"] = pd.to_datetime(df["release_time"], utc=True)
    return df


def load_pool_earnings(
    engine: Engine, start: date | None = None, end: date | None = None
) -> pd.DataFrame:
    """The pool's earnings events, as `load_earnings`."""
    return load_earnings(engine, start=start, end=end, table=pool_earnings_events)
