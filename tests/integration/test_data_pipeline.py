from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import Engine, func, select

from fintech_larper.data.db import init_db
from fintech_larper.data.ingest import IngestionValidationError, ingest
from fintech_larper.data.load import load_bars, load_earnings, load_market
from fintech_larper.data.schema import (
    daily_bars,
    earnings_events,
    ingestion_runs,
    market_bars,
    tickers,
)
from fintech_larper.data.snapshot import (
    SnapshotMismatchError,
    content_hash,
    export_snapshot,
)
from tests.factories import raw_earnings_dates, raw_yfinance_history

pytestmark = pytest.mark.integration

START, END = date(2024, 1, 1), date(2024, 2, 1)  # 21 sessions
EARNINGS_START = date(2023, 1, 1)  # 2023-01-03 + every 63rd session: 5 events
SEEDS = {"NVDA": 1, "XOM": 2, "^GSPC": 3, "^VIX": 4}
STOCKS = ["NVDA", "XOM"]


def fake_fetch(ticker: str, start: date, end: date) -> pd.DataFrame:
    return raw_yfinance_history(start, end, seed=SEEDS[ticker])


def fake_earnings(ticker: str) -> pd.DataFrame:
    # Includes a scheduled (future) release, which must not be stored.
    return raw_earnings_dates(EARNINGS_START, date(2024, 6, 1))


def run_ingest(engine: Engine, stocks=STOCKS, fetch=fake_fetch, **kwargs):
    return ingest(
        engine,
        stocks,
        START,
        END,
        fetch=fetch,
        fetch_earnings=kwargs.pop("fetch_earnings", fake_earnings),
        earnings_start=EARNINGS_START,
        **kwargs,
    )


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
    first = run_ingest(engine)
    second = run_ingest(engine)

    expected = {"daily_bars": 2 * 21, "market_bars": 2 * 21, "earnings_events": 2 * 5}
    assert first.rows == second.rows == expected
    assert count(engine, daily_bars) == 2 * 21
    assert count(engine, market_bars) == 2 * 21
    assert count(engine, earnings_events) == 2 * 5
    assert [r.status for r in runs(engine)] == ["succeeded", "succeeded"]
    assert runs(engine)[0].tickers == [*STOCKS, "^GSPC", "^VIX"]
    assert runs(engine)[0].rows_upserted == sum(expected.values())


def test_ingest_stores_market_and_earnings(engine: Engine) -> None:
    run_ingest(engine)

    market = load_market(engine, ["^VIX"])
    assert list(market.columns) == [
        "symbol",
        "session_date",
        "open",
        "high",
        "low",
        "close",
    ]
    expected = fake_fetch("^VIX", START, END)["Close"].to_numpy()
    assert market["close"].to_numpy() == pytest.approx(expected)

    events = load_earnings(engine, ["XOM"])
    raw = fake_earnings("XOM")
    past = raw.index[raw.index < pd.Timestamp(END, tz="America/New_York")]
    assert sorted(events["release_time"]) == sorted(past.tz_convert("UTC"))
    assert (events["session_date"] > events["release_time"].dt.tz_localize(None)).all()


def test_ingest_overwrites_revised_values(engine: Engine) -> None:
    run_ingest(engine, ["NVDA"])

    def revised_fetch(ticker: str, start: date, end: date) -> pd.DataFrame:
        raw = fake_fetch(ticker, start, end)
        raw["Adj Close"] = raw["Adj Close"] * 0.5
        return raw

    result = run_ingest(engine, ["NVDA"], fetch=revised_fetch)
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
        run_ingest(engine, fetch=gappy_fetch)

    assert count(engine, daily_bars) == 0  # all-or-nothing: NVDA was valid too
    (run,) = runs(engine)
    assert run.status == "failed"
    assert "XOM" in run.error
    assert run.finished_at is not None


def test_moved_earnings_release_replaces_the_old_row(engine: Engine) -> None:
    run_ingest(engine)
    original = load_earnings(engine, ["NVDA"])

    def moved(ticker: str) -> pd.DataFrame:
        # Yahoo corrects the third release from 16:00 to 07:00 the same day.
        raw = fake_earnings(ticker).sort_index()
        index = raw.index.to_list()
        index[2] = index[2] - pd.Timedelta(hours=9)
        return raw.set_axis(pd.DatetimeIndex(index, name=raw.index.name))

    run_ingest(engine, fetch_earnings=moved)
    events = load_earnings(engine, ["NVDA"])

    assert len(events) == len(original)
    assert events["session_date"][2] < original["session_date"][2]
    assert count(engine, earnings_events) == 2 * 5


def test_failed_earnings_writes_no_bars(engine: Engine) -> None:
    def missing_event(ticker: str) -> pd.DataFrame:
        raw = fake_earnings(ticker)
        return raw.drop(raw.index[2]) if ticker == "NVDA" else raw

    with pytest.raises(IngestionValidationError, match="NVDA earnings"):
        run_ingest(engine, fetch_earnings=missing_event)

    assert count(engine, daily_bars) == count(engine, market_bars) == 0
    assert count(engine, earnings_events) == 0


def test_load_bars_filters(engine: Engine) -> None:
    run_ingest(engine)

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
    run_ingest(engine)

    for dataset, start, rows in (
        ("bars", START, 2 * 21),
        ("market", START, 2 * 21),
        ("earnings", EARNINGS_START, 2 * 5),
    ):
        info = export_snapshot(engine, tmp_path, start, END, dataset)
        assert info.written
        assert info.rows == rows
        assert info.path.name == f"{dataset}_{start:%Y%m%d}_{END:%Y%m%d}.parquet"
        assert info.path.with_suffix(".sha256").read_text().startswith(info.sha256)
        assert content_hash(pd.read_parquet(info.path)) == info.sha256


def test_export_snapshot_never_overwrites(engine: Engine, tmp_path: Path) -> None:
    run_ingest(engine, ["NVDA"])
    first = export_snapshot(engine, tmp_path, START, END)

    again = export_snapshot(engine, tmp_path, START, END)
    assert not again.written
    assert again.sha256 == first.sha256

    def revised_fetch(ticker: str, start: date, end: date) -> pd.DataFrame:
        raw = fake_fetch(ticker, start, end)
        raw["Adj Close"] = raw["Adj Close"] * 0.5
        return raw

    run_ingest(engine, ["NVDA"], fetch=revised_fetch)
    with pytest.raises(SnapshotMismatchError, match="never overwritten"):
        export_snapshot(engine, tmp_path, START, END)
    assert content_hash(pd.read_parquet(first.path)) == first.sha256


def test_export_snapshot_restores_a_missing_hash_file(
    engine: Engine, tmp_path: Path
) -> None:
    run_ingest(engine, ["NVDA"])
    first = export_snapshot(engine, tmp_path, START, END)
    sidecar = first.path.with_suffix(".sha256")
    sidecar.unlink()

    again = export_snapshot(engine, tmp_path, START, END)
    assert not again.written
    assert sidecar.read_text() == f"{first.sha256}  {first.path.name}\n"
    assert not list(tmp_path.glob("*.partial"))
