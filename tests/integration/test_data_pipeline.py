from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import Engine, func, select

from fintech_larper.data.db import init_db
from fintech_larper.data.ingest import IngestionValidationError, ingest
from fintech_larper.data.load import load_bars
from fintech_larper.data.schema import daily_bars, ingestion_runs, tickers
from fintech_larper.data.snapshot import content_hash, export_snapshot
from tests.factories import raw_yfinance_history

pytestmark = pytest.mark.integration

START, END = date(2024, 1, 1), date(2024, 2, 1)  # 21 sessions
SEEDS = {"NVDA": 1, "XOM": 2}


def fake_fetch(ticker: str, start: date, end: date) -> pd.DataFrame:
    return raw_yfinance_history(start, end, seed=SEEDS[ticker])


def count(engine: Engine, table) -> int:
    with engine.connect() as conn:
        return conn.execute(select(func.count()).select_from(table)).scalar_one()


def runs(engine: Engine) -> list:
    with engine.connect() as conn:
        return conn.execute(select(ingestion_runs).order_by(ingestion_runs.c.id)).all()


def test_init_db_is_idempotent(engine: Engine) -> None:
    init_db(engine)
    assert count(engine, tickers) == 5


def test_ingest_is_idempotent(engine: Engine) -> None:
    first = ingest(engine, list(SEEDS), START, END, fetch=fake_fetch)
    second = ingest(engine, list(SEEDS), START, END, fetch=fake_fetch)

    assert first.rows_upserted == second.rows_upserted == 2 * 21
    assert count(engine, daily_bars) == 2 * 21
    assert [r.status for r in runs(engine)] == ["succeeded", "succeeded"]


def test_ingest_overwrites_revised_values(engine: Engine) -> None:
    ingest(engine, ["NVDA"], START, END, fetch=fake_fetch)

    def revised_fetch(ticker: str, start: date, end: date) -> pd.DataFrame:
        raw = fake_fetch(ticker, start, end)
        raw["Adj Close"] = raw["Adj Close"] * 0.5
        return raw

    result = ingest(engine, ["NVDA"], START, END, fetch=revised_fetch)
    df = load_bars(engine, ["NVDA"])
    expected = fake_fetch("NVDA", START, END)["Adj Close"].to_numpy() * 0.5
    assert df["adj_close"].to_numpy() == pytest.approx(expected)
    with engine.connect() as conn:
        run_ids = conn.execute(select(daily_bars.c.ingestion_run_id).distinct()).all()
    assert run_ids == [(result.run_id,)]


def test_failed_validation_writes_nothing(engine: Engine) -> None:
    def gappy_fetch(ticker: str, start: date, end: date) -> pd.DataFrame:
        raw = fake_fetch(ticker, start, end)
        return raw.drop(raw.index[5]) if ticker == "XOM" else raw

    with pytest.raises(IngestionValidationError, match="missing_sessions"):
        ingest(engine, list(SEEDS), START, END, fetch=gappy_fetch)

    assert count(engine, daily_bars) == 0  # all-or-nothing: NVDA was valid too
    (run,) = runs(engine)
    assert run.status == "failed"
    assert "XOM" in run.error
    assert run.finished_at is not None


def test_load_bars_filters(engine: Engine) -> None:
    ingest(engine, list(SEEDS), START, END, fetch=fake_fetch)

    df = load_bars(
        engine,
        tickers=["XOM"],
        start=date(2024, 1, 10),
        end=date(2024, 1, 19),
        columns=["close"],
    )
    assert list(df.columns) == ["ticker", "session_date", "close"]
    assert set(df["ticker"]) == {"XOM"}
    assert df["session_date"].min() == pd.Timestamp("2024-01-10")
    assert df["session_date"].max() == pd.Timestamp("2024-01-19")
    assert df["session_date"].is_monotonic_increasing


def test_export_snapshot(engine: Engine, tmp_path: Path) -> None:
    ingest(engine, list(SEEDS), START, END, fetch=fake_fetch)

    info = export_snapshot(engine, tmp_path, START, END)

    assert info.rows == 2 * 21
    assert info.path.exists()
    assert info.path.with_suffix(".sha256").read_text().startswith(info.sha256)
    assert content_hash(pd.read_parquet(info.path)) == info.sha256
