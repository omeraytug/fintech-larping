"""Pool ingestion against a database: each company in its own transaction,
the record in `pool_attempts`, resuming after a failure, and the pool
snapshots beside the five stocks' (docs/POOL_SPEC.md §2.2–2.3)."""

from datetime import date

import pandas as pd
import pytest
from sqlalchemy import Engine, func, select

from fintech_larper.data import pool_ingest as pi
from fintech_larper.data.schema import (
    daily_bars,
    ingestion_runs,
    pool_attempts,
    pool_daily_bars,
    pool_earnings_events,
)
from fintech_larper.data.snapshot import export_snapshot, load_snapshot
from tests.factories import raw_earnings_dates, raw_yfinance_history

pytestmark = pytest.mark.integration

TODAY = date(2026, 12, 18)
HISTORIES = {
    "AAA": raw_yfinance_history(pi.FETCH_START, TODAY, seed=1),
    "BBB": raw_yfinance_history(pi.FETCH_START, TODAY, seed=2),
    "GONE": pd.DataFrame(),
}
TICKERS = pd.DataFrame(
    [
        ("I1", "Alpha", "large", "AAA", "openfigi-isin", ""),
        ("I2", "Beta", "mid", "BBB", "override", "2021 ticker"),
        ("I3", "Gone", "small", "GONE", "override", "acquired"),
    ],
    columns=["isin", "name", "stratum", "ticker", "source", "note"],
)


def close_on(ticker: str) -> float:
    raw = HISTORIES[ticker]
    return float(raw.loc[raw.index.date == pi.PRICE_DATE, "Close"].iloc[0])


# BBB's hand-set ticker is someone else's: its price is 30% off.
PRICES = pd.Series({"I1": close_on("AAA"), "I2": close_on("BBB") * 1.3, "I3": 50.0})


def fetch(ticker: str, start: date, end: date) -> pd.DataFrame:
    return HISTORIES[ticker]


def fetch_earnings(ticker: str) -> pd.DataFrame:
    return raw_earnings_dates(pi.FETCH_START, TODAY)


def run(engine: Engine, tickers=TICKERS, **kwargs) -> pd.DataFrame:
    kwargs.setdefault("fetch", fetch)
    return pi.ingest_pool(
        engine,
        tickers,
        PRICES,
        today=TODAY,
        fetch_earnings=kwargs.pop("fetch_earnings", fetch_earnings),
        pause=0,
        confirm_pause=0,
        **kwargs,
    )


def count(engine: Engine, table) -> int:
    with engine.connect() as conn:
        return conn.execute(select(func.count()).select_from(table)).scalar_one()


def test_each_company_is_recorded_and_only_kept_ones_have_rows(engine: Engine) -> None:
    new = run(engine).set_index("isin")
    assert new["status"].to_dict() == {
        "I1": "kept",
        "I2": "price_check",
        "I3": "no_data",
    }
    assert new.loc["I1", "bars"] == count(engine, pool_daily_bars) > 2_500
    assert new.loc["I1", "events"] == count(engine, pool_earnings_events) > 40
    assert new.loc["I2", "yahoo_price"] == pytest.approx(close_on("BBB"))
    assert count(engine, daily_bars) == 0  # the five stocks' table is untouched
    with engine.connect() as conn:
        status = conn.execute(select(ingestion_runs.c.status)).scalars().all()
    assert status == ["succeeded"]
    assert run(engine).empty  # nothing left to try


def test_an_interrupted_run_keeps_what_it_decided_and_resumes(engine: Engine) -> None:
    def flaky(ticker, start, end):
        if ticker == "BBB":
            raise ConnectionError("rate limited")
        return fetch(ticker, start, end)

    with pytest.raises(RuntimeError, match=r"fetching BBB \(I2\)") as failed:
        run(engine, fetch=flaky)
    assert isinstance(failed.value.__cause__, ConnectionError)
    assert list(pi.load_attempts(engine)["isin"]) == ["I1"]
    resumed = run(engine)
    assert sorted(resumed["isin"]) == ["I2", "I3"]
    with engine.connect() as conn:
        status = (
            conn.execute(select(ingestion_runs.c.status).order_by(ingestion_runs.c.id))
            .scalars()
            .all()
        )
    assert status == ["failed", "succeeded"]


def test_a_corrected_hand_set_ticker_is_tried_once_more(engine: Engine) -> None:
    run(engine)
    corrected = TICKERS.copy()
    corrected.loc[1, ["ticker", "note"]] = ["AAA2", "corrected after the check"]
    HISTORIES["AAA2"] = raw_yfinance_history(pi.FETCH_START, TODAY, seed=2)
    try:
        new = run(engine, tickers=corrected)
    finally:
        del HISTORIES["AAA2"]
    assert list(new["ticker"]) == ["AAA2"]
    assert len(pi.load_attempts(engine)) == 4


def test_pool_snapshots_are_files_of_their_own(engine: Engine, tmp_path) -> None:
    run(engine, limit=1)
    info = export_snapshot(
        engine, tmp_path, date(2016, 1, 1), date(2026, 10, 2), "pool_bars"
    )
    assert info.path.name == "pool_bars_20160101_20261002.parquet"
    assert set(load_snapshot(info.path, info.sha256)["ticker"]) == {"AAA"}
    info = export_snapshot(
        engine, tmp_path, date(2014, 1, 1), date(2026, 10, 2), "pool_earnings"
    )
    assert info.path.name == "pool_earnings_20140101_20261002.parquet"
    assert info.rows == count(engine, pool_earnings_events)


def test_an_empty_answer_is_asked_again_before_a_company_is_lost(
    engine: Engine,
) -> None:
    calls = []

    def throttled(ticker, start, end):
        calls.append(ticker)
        if ticker == "AAA" and calls.count("AAA") == 1:
            return pd.DataFrame()  # what yfinance gives when throttled
        return fetch(ticker, start, end)

    earnings_calls = []

    def throttled_earnings(ticker):
        earnings_calls.append(ticker)
        return None if len(earnings_calls) == 1 else fetch_earnings(ticker)

    new = run(engine, fetch=throttled, fetch_earnings=throttled_earnings)
    assert new.set_index("isin")["status"].to_dict() == {
        "I1": "kept",
        "I2": "price_check",
        "I3": "no_data",
    }
    assert calls.count("AAA") == 2 and calls.count("GONE") == 2
    assert earnings_calls == ["AAA", "AAA"]


def test_an_interrupted_run_is_recorded_as_failed(engine: Engine) -> None:
    def interrupted(ticker, start, end):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run(engine, fetch=interrupted)
    with engine.connect() as conn:
        status = conn.execute(select(ingestion_runs.c.status)).scalars().all()
    assert status == ["failed"]


def test_a_company_decided_again_keeps_its_first_decision(engine: Engine) -> None:
    run(engine)
    first = "earnings: earnings_gaps: 1 gap(s) between events outside 42-84 sessions"
    with engine.begin() as conn:  # AAA as the five stocks' rule left it
        conn.execute(
            pool_attempts.update()
            .where(pool_attempts.c.isin == "I1")
            .values(status="earnings", detail=first.split(": ", 1)[1])
        )
        conn.execute(pool_daily_bars.delete())
        conn.execute(pool_earnings_events.delete())
    again = run(engine)
    assert list(again["isin"]) == ["I1"]
    row = pi.load_attempts(engine).set_index("isin").loc["I1"]
    assert row["status"] == "kept" and row["earlier"] == first
    assert count(engine, pool_daily_bars) == row["bars"]
    assert run(engine).empty  # decided again only once
