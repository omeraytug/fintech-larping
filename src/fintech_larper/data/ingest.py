"""Ingestion pipeline: Yahoo Finance -> normalize -> validate -> PostgreSQL.

A run is all-or-nothing: every ticker is fetched and validated first, and
rows are only written if every ticker passes. Each run is recorded in
`ingestion_runs`. Writes are upserts, so re-running is idempotent.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd
import yfinance as yf
from sqlalchemy import Connection, Engine, func, insert, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from fintech_larper.calendar import xnys_sessions
from fintech_larper.data.db import seed_tickers
from fintech_larper.data.schema import daily_bars, ingestion_runs
from fintech_larper.data.validate import ValidationReport, validate_bars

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
UPSERT_CHUNK = 2000

Fetcher = Callable[[str, date, date], pd.DataFrame]


class IngestionValidationError(RuntimeError):
    def __init__(self, reports: list[ValidationReport]):
        self.reports = reports
        super().__init__(
            "Validation failed:\n" + "\n".join(r.summary() for r in reports)
        )


@dataclass(frozen=True)
class IngestResult:
    run_id: int
    rows_upserted: int
    reports: list[ValidationReport]


def fetch_history(ticker: str, start: date, end: date) -> pd.DataFrame:
    """Raw daily history from Yahoo Finance. `end` is exclusive."""
    return yf.Ticker(ticker).history(
        start=start.isoformat(),
        end=end.isoformat(),
        interval="1d",
        auto_adjust=False,
        actions=True,
    )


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

    index = pd.DatetimeIndex(raw.index)
    if index.tz is not None:
        index = index.tz_convert(MARKET_TZ).tz_localize(None)

    df = raw[list(COLUMN_MAP)].rename(columns=COLUMN_MAP).reset_index(drop=True)
    df.insert(0, "session_date", index.normalize())
    df.insert(0, "ticker", ticker)
    return df.sort_values("session_date", ignore_index=True)


def expected_range(start: date, end: date) -> tuple[date, date]:
    """First and last XNYS session the data should cover for [start, end)."""
    sessions = xnys_sessions(start, end - timedelta(days=1))
    if sessions.empty:
        raise ValueError(f"No trading sessions between {start} and {end}")
    return sessions[0].date(), sessions[-1].date()


def _records(df: pd.DataFrame, run_id: int) -> list[dict]:
    out = df[BAR_COLUMNS].copy()
    out["session_date"] = out["session_date"].dt.date
    out["volume"] = out["volume"].astype("int64")
    out["ingestion_run_id"] = run_id
    return out.to_dict(orient="records")


def upsert_bars(conn: Connection, df: pd.DataFrame, run_id: int) -> int:
    records = _records(df, run_id)
    updatable = [c for c in BAR_COLUMNS if c not in ("ticker", "session_date")]
    for i in range(0, len(records), UPSERT_CHUNK):
        stmt = pg_insert(daily_bars).values(records[i : i + UPSERT_CHUNK])
        stmt = stmt.on_conflict_do_update(
            index_elements=[daily_bars.c.ticker, daily_bars.c.session_date],
            set_={
                **{c: stmt.excluded[c] for c in updatable},
                "ingestion_run_id": stmt.excluded.ingestion_run_id,
                "ingested_at": func.now(),
            },
        )
        conn.execute(stmt)
    return len(records)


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
) -> IngestResult:
    """Fetch, validate, and upsert daily bars for [start, end)."""
    seed_tickers(engine)
    run_id = _start_run(engine, tickers, start, end)
    try:
        first_session, last_session = expected_range(start, end)
        frames, reports = [], []
        for ticker in tickers:
            log.info("Fetching %s from %s to %s", ticker, start, end)
            df = normalize_history(fetch(ticker, start, end), ticker)
            report = validate_bars(df, ticker, first_session, last_session)
            log.info(report.summary())
            frames.append(df)
            reports.append(report)

        failed = [r for r in reports if not r.ok]
        if failed:
            raise IngestionValidationError(failed)

        with engine.begin() as conn:
            rows = upsert_bars(conn, pd.concat(frames, ignore_index=True), run_id)
    except Exception as exc:
        _finish_run(engine, run_id, "failed", error=str(exc))
        raise

    _finish_run(engine, run_id, "succeeded", rows_upserted=rows)
    log.info("Run %s upserted %s rows", run_id, rows)
    return IngestResult(run_id=run_id, rows_upserted=rows, reports=reports)
