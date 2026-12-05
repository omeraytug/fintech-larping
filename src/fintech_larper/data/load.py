"""Read path for ML code. Models and evaluation load bars only through here."""

from collections.abc import Sequence
from datetime import date

import pandas as pd
from sqlalchemy import Engine, select

from fintech_larper.data.schema import daily_bars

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


def load_bars(
    engine: Engine,
    tickers: Sequence[str] | None = None,
    start: date | None = None,
    end: date | None = None,
    columns: Sequence[str] = DATA_COLUMNS,
) -> pd.DataFrame:
    """Load daily bars as a long frame sorted by (ticker, session_date).

    `start` and `end` are inclusive. `session_date` is a tz-naive Timestamp.
    """
    unknown = set(columns) - set(DATA_COLUMNS)
    if unknown:
        raise ValueError(f"Unknown columns: {sorted(unknown)}")

    query = select(
        daily_bars.c.ticker,
        daily_bars.c.session_date,
        *(daily_bars.c[c] for c in columns),
    ).order_by(daily_bars.c.ticker, daily_bars.c.session_date)
    if tickers is not None:
        query = query.where(daily_bars.c.ticker.in_(list(tickers)))
    if start is not None:
        query = query.where(daily_bars.c.session_date >= start)
    if end is not None:
        query = query.where(daily_bars.c.session_date <= end)

    with engine.connect() as conn:
        df = pd.read_sql(query, conn)
    df["session_date"] = pd.to_datetime(df["session_date"])
    return df
