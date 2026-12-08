"""Ingestion pipeline: Yahoo Finance -> normalize -> validate -> PostgreSQL.

A run stores three datasets: the stocks' daily bars, the market series
(`MARKET_SYMBOLS`) and the stocks' past earnings release times. It is
all-or-nothing: everything is fetched and validated first, and rows are only
written if every series passes. Each run is recorded in `ingestion_runs`.
Bars are upserted; the stocks' earnings in the fetched range are replaced, so
a release Yahoo moved does not leave its old row. Re-running is idempotent.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd
import yfinance as yf
from sqlalchemy import Connection, Engine, Table, delete, func, insert, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from fintech_larper.calendar import reaction_sessions, xnys_sessions
from fintech_larper.config import EARNINGS_START, MARKET_SYMBOLS
from fintech_larper.data.db import seed_tickers
from fintech_larper.data.schema import (
    daily_bars,
    earnings_events,
    ingestion_runs,
    market_bars,
)
from fintech_larper.data.validate import (
    ValidationReport,
    validate_bars,
    validate_earnings,
    validate_market,
)

log = logging.getLogger(__name__)

MARKET_TZ = "America/New_York"

# yfinance column -> database column
COLUMN_MAP = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
    "Dividends": "dividends",
    "Stock Splits": "stock_splits",
}
BAR_COLUMNS = ["ticker", "session_date", *COLUMN_MAP.values()]
MARKET_COLUMN_MAP = {"Open": "open", "High": "high", "Low": "low", "Close": "close"}
MARKET_COLUMNS = ["symbol", "session_date", *MARKET_COLUMN_MAP.values()]
EARNINGS_COLUMNS = ["ticker", "session_date", "release_time"]
# Yahoo returns the most recent events first; 100 reaches back to about 2002,
# well before EARNINGS_START.
EARNINGS_LIMIT = 100
UPSERT_CHUNK = 2000

Fetcher = Callable[[str, date, date], pd.DataFrame]
EarningsFetcher = Callable[[str], pd.DataFrame | None]


class IngestionValidationError(RuntimeError):
    def __init__(self, reports: list[ValidationReport]):
        self.reports = reports
        super().__init__(
            "Validation failed:\n" + "\n".join(r.summary() for r in reports)
        )


@dataclass(frozen=True)
class IngestResult:
    run_id: int
    rows: dict[str, int]  # rows upserted per table
    reports: list[ValidationReport]

    @property
    def rows_upserted(self) -> int:
        return sum(self.rows.values())


def fetch_history(ticker: str, start: date, end: date) -> pd.DataFrame:
    """Raw daily history from Yahoo Finance. `end` is exclusive."""
    return yf.Ticker(ticker).history(
        start=start.isoformat(),
        end=end.isoformat(),
        interval="1d",
        auto_adjust=False,
        actions=True,
    )


def fetch_earnings_dates(ticker: str) -> pd.DataFrame | None:
    """Raw earnings dates from Yahoo Finance, indexed by release time."""
    return yf.Ticker(ticker).get_earnings_dates(limit=EARNINGS_LIMIT)


def _session_dates(raw: pd.DataFrame) -> pd.DatetimeIndex:
    index = pd.DatetimeIndex(raw.index)
    if index.tz is not None:
        index = index.tz_convert(MARKET_TZ).tz_localize(None)
    return index.normalize()


def normalize_history(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Convert a raw yfinance frame into the `daily_bars` column layout.

    `session_date` is a tz-naive midnight Timestamp of the NYSE session date.
    """
    if raw.empty:
        return pd.DataFrame(columns=BAR_COLUMNS)

    missing = set(COLUMN_MAP) - set(raw.columns)
    if missing:
        raise ValueError(
            f"{ticker}: yfinance response is missing columns {sorted(missing)}"
        )

    df = raw[list(COLUMN_MAP)].rename(columns=COLUMN_MAP).reset_index(drop=True)
    df.insert(0, "session_date", _session_dates(raw))
    df.insert(0, "ticker", ticker)
    return df.sort_values("session_date", ignore_index=True)


def normalize_market(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Convert a raw yfinance index frame into the `market_bars` layout.

    Cboe publishes VIX on some days the NYSE is closed (e.g. Memorial Day
    2026). The stocks have no bars on those days, so they are dropped.
    """
    if raw.empty:
        return pd.DataFrame(columns=MARKET_COLUMNS)

    missing = set(MARKET_COLUMN_MAP) - set(raw.columns)
    if missing:
        raise ValueError(
            f"{symbol}: yfinance response is missing columns {sorted(missing)}"
        )

    df = raw[list(MARKET_COLUMN_MAP)].rename(columns=MARKET_COLUMN_MAP)
    df = df.reset_index(drop=True)
    df.insert(0, "session_date", _session_dates(raw))
    df.insert(0, "symbol", symbol)

    dates = pd.DatetimeIndex(df["session_date"])
    off = ~dates.isin(xnys_sessions(dates.min(), dates.max()))
    if off.any():
        log.info(
            "%s: dropping %d non-NYSE day(s): %s",
            symbol,
            off.sum(),
            ", ".join(dates[off].strftime("%Y-%m-%d")),
        )
    return df[~off].sort_values("session_date", ignore_index=True)


def normalize_earnings(
    raw: pd.DataFrame | None, ticker: str, start: date, end: date
) -> pd.DataFrame:
    """Past release times in [start, end) (New York dates) as `earnings_events`.

    Yahoo also lists scheduled releases; `end` (exclusive, today by default)
    drops them. EPS columns are discarded (see `earnings_events`).
    """
    # Only the index is read, so a frame without columns still has events.
    if raw is None or len(raw) == 0:
        return pd.DataFrame(columns=EARNINGS_COLUMNS)

    released = pd.DatetimeIndex(raw.index)
    if released.tz is None:
        raise ValueError(f"{ticker}: earnings release times have no timezone")
    local = released.tz_convert(MARKET_TZ).tz_localize(None).normalize()
    released = released[
        (local >= pd.Timestamp(start)) & (local < pd.Timestamp(end))
    ].tz_convert("UTC")

    df = pd.DataFrame(
        {
            "ticker": ticker,
            "session_date": reaction_sessions(released),
            "release_time": released,
        }
    )
    return df.sort_values("session_date", ignore_index=True)


def expected_range(start: date, end: date) -> tuple[date, date]:
    """First and last XNYS session the data should cover for [start, end)."""
    sessions = xnys_sessions(start, end - timedelta(days=1))
    if sessions.empty:
        raise ValueError(f"No trading sessions between {start} and {end}")
    return sessions[0].date(), sessions[-1].date()


def _records(df: pd.DataFrame, run_id: int) -> list[dict]:
    out = df.copy()
    out["session_date"] = out["session_date"].dt.date
    if "volume" in out:
        out["volume"] = out["volume"].astype("int64")
    out["ingestion_run_id"] = run_id
    return out.to_dict(orient="records")


def upsert_rows(conn: Connection, table: Table, df: pd.DataFrame, run_id: int) -> int:
    """Insert or update rows on the table's primary key."""
    if df.empty:
        return 0
    records = _records(df, run_id)
    keys = [c.name for c in table.primary_key.columns]
    updatable = [c for c in df.columns if c not in keys]
    for i in range(0, len(records), UPSERT_CHUNK):
        stmt = pg_insert(table).values(records[i : i + UPSERT_CHUNK])
        stmt = stmt.on_conflict_do_update(
            index_elements=[table.c[k] for k in keys],
            set_={
                **{c: stmt.excluded[c] for c in updatable},
                "ingestion_run_id": stmt.excluded.ingestion_run_id,
                "ingested_at": func.now(),
            },
        )
        conn.execute(stmt)
    return len(records)


def delete_earnings(
    conn: Connection, tickers: list[str], start: date, end: date
) -> int:
    """Delete the tickers' events released in [start, end) (New York dates).

    Ingest replaces this range with the validated download: a release Yahoo
    has moved to another session would otherwise leave its old row behind.
    """
    after = pd.Timestamp(start, tz=MARKET_TZ)
    before = pd.Timestamp(end, tz=MARKET_TZ)
    result = conn.execute(
        delete(earnings_events).where(
            earnings_events.c.ticker.in_(tickers),
            earnings_events.c.release_time >= after,
            earnings_events.c.release_time < before,
        )
    )
    return result.rowcount


def _start_run(engine: Engine, tickers: list[str], start: date, end: date) -> int:
    with engine.begin() as conn:
        return conn.execute(
            insert(ingestion_runs)
            .values(
                status="running",
                tickers=tickers,
                start_date=start,
                end_date=end,
                yfinance_version=yf.__version__,
            )
            .returning(ingestion_runs.c.id)
        ).scalar_one()


def _finish_run(engine: Engine, run_id: int, status: str, **values) -> None:
    with engine.begin() as conn:
        conn.execute(
            update(ingestion_runs)
            .where(ingestion_runs.c.id == run_id)
            .values(status=status, finished_at=func.now(), **values)
        )


def ingest(
    engine: Engine,
    tickers: list[str],
    start: date,
    end: date,
    fetch: Fetcher = fetch_history,
    fetch_earnings: EarningsFetcher = fetch_earnings_dates,
    market_symbols: tuple[str, ...] = MARKET_SYMBOLS,
    earnings_start: date = EARNINGS_START,
) -> IngestResult:
    """Fetch, validate, and upsert bars and market series for [start, end)
    and the tickers' earnings releases for [earnings_start, end)."""
    seed_tickers(engine)
    run_id = _start_run(engine, [*tickers, *market_symbols], start, end)
    try:
        first_session, last_session = expected_range(start, end)
        last_earnings_session = expected_range(earnings_start, end)[1]
        frames: dict[Table, list[pd.DataFrame]] = {
            daily_bars: [],
            market_bars: [],
            earnings_events: [],
        }
        reports = []

        def collect(table: Table, df: pd.DataFrame, report: ValidationReport):
            log.info(report.summary())
            frames[table].append(df)
            reports.append(report)

        for ticker in tickers:
            log.info("Fetching %s from %s to %s", ticker, start, end)
            df = normalize_history(fetch(ticker, start, end), ticker)
            collect(
                daily_bars, df, validate_bars(df, ticker, first_session, last_session)
            )
        for symbol in market_symbols:
            log.info("Fetching %s from %s to %s", symbol, start, end)
            df = normalize_market(fetch(symbol, start, end), symbol)
            collect(
                market_bars,
                df,
                validate_market(df, symbol, first_session, last_session),
            )
        for ticker in tickers:
            log.info("Fetching %s earnings from %s to %s", ticker, earnings_start, end)
            df = normalize_earnings(fetch_earnings(ticker), ticker, earnings_start, end)
            collect(
                earnings_events,
                df,
                validate_earnings(df, ticker, earnings_start, last_earnings_session),
            )

        failed = [r for r in reports if not r.ok]
        if failed:
            raise IngestionValidationError(failed)

        with engine.begin() as conn:
            replaced = delete_earnings(conn, tickers, earnings_start, end)
            log.info("Replacing %d stored earnings event(s)", replaced)
            rows = {
                table.name: upsert_rows(
                    conn, table, pd.concat(dfs, ignore_index=True), run_id
                )
                for table, dfs in frames.items()
                if dfs
            }
    except Exception as exc:
        _finish_run(engine, run_id, "failed", error=str(exc))
        raise

    result = IngestResult(run_id=run_id, rows=rows, reports=reports)
    _finish_run(engine, run_id, "succeeded", rows_upserted=result.rows_upserted)
    log.info("Run %s upserted %s", run_id, rows)
    return result
