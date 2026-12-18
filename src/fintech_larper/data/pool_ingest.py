"""Pool ingestion (docs/POOL_SPEC.md §2.2–2.3): Yahoo bars and earnings for
the 500 drawn companies, into tables of their own.

Unlike the five stocks' ingest, each company is decided on its own and
written in its own transaction, so an interrupted run resumes where it
stopped: a company already tried with the same ticker is skipped. Each try
leaves one row in `pool_attempts`, the ingestion record: `kept`, or the first
reason it was lost, in this order:

- `no_data`: Yahoo has no bars for the ticker.
- `price_check`: Yahoo's 2021-12-31 close, multiplied back by every later
  split, is not within 1% of the filing's price (§2.1): the ticker is wrong,
  or now belongs to another company.
- `bars`, `earnings`: the bar or earnings checks of the five stocks fail
  (`data.validate`), with the pool's own earnings gap rule
  (`POOL_EARNINGS_GAPS`); never repaired (D7).

History is fetched from 2014 to today in one request: its first bar dates the
listing, and it holds every split since 2021, which the price check needs.
Bars are stored from 2016 to 2026-10-02; earnings release times from 2014.
For a stock listed later, both checks start at its first bar.
"""

import logging
import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta

import pandas as pd
from sqlalchemy import Engine, insert, select, text, update

from fintech_larper.config import EARNINGS_START, EVAL_END, HISTORY_START
from fintech_larper.data.ingest import (
    _finish_run,
    _start_run,
    expected_range,
    fetch_earnings_dates,
    fetch_history,
    normalize_earnings,
    normalize_history,
    upsert_rows,
)
from fintech_larper.data.schema import (
    pool_attempts,
    pool_daily_bars,
    pool_earnings_events,
)
from fintech_larper.data.validate import (
    ValidationReport,
    validate_bars,
    validate_earnings,
)

log = logging.getLogger(__name__)

PRICE_DATE = date(2021, 12, 31)  # the filings' report date
PRICE_TOLERANCE = 0.01
FETCH_START = EARNINGS_START  # one history request covers both uses
STORE_END = EVAL_END + timedelta(days=1)  # exclusive
PAUSE = 2.0  # seconds between companies
# A throttled Yahoo often answers with nothing rather than an error, so an
# empty answer is asked again after this pause before a company is lost.
CONFIRM_PAUSE = 30.0
# POOL_SPEC.md §2.3: the pool's earnings gap rule (the five stocks': 42-84).
# A missing quarter leaves a gap near 126 sessions; an extra event splits a
# quarter into two gaps, one under 35.
POOL_EARNINGS_GAPS = (35, 110)
# A company lost on these checks alone, under the five stocks' gap rule, is
# decided once more under the pool's.
REDECIDED_CHECKS = frozenset({"earnings_gaps", "duplicate_dates"})

Fetcher = Callable[[str, date, date], pd.DataFrame]
EarningsFetcher = Callable[[str], pd.DataFrame | None]


@dataclass
class Outcome:
    """What one try of one company found. Rows are written only if kept."""

    status: str
    detail: str = ""
    yahoo_price: float | None = None
    first_bar: date | None = None
    bars: pd.DataFrame = field(default_factory=pd.DataFrame)
    events: pd.DataFrame = field(default_factory=pd.DataFrame)


def price_check(history: pd.DataFrame, filing_price: float) -> tuple[float | None, str]:
    """Yahoo's close on PRICE_DATE in the shares of that day, and why it
    fails the check ("" if it passes).

    Yahoo's Close is adjusted for every split up to today; multiplying it by
    the splits after PRICE_DATE gives back the price the filing saw.
    """
    if not (math.isfinite(filing_price) and filing_price > 0):
        return None, f"no usable filing price ({filing_price})"
    dates = pd.DatetimeIndex(history["session_date"])
    on_day = history.loc[dates == pd.Timestamp(PRICE_DATE), "close"]
    if on_day.empty:
        first = dates.min().date() if len(dates) else None
        return None, f"no bar on {PRICE_DATE} (first bar {first})"
    later = history.loc[
        (dates > pd.Timestamp(PRICE_DATE)) & (history["stock_splits"] > 0),
        "stock_splits",
    ]
    price = float(on_day.iloc[0]) * math.prod(later)
    ratio = price / filing_price
    if not math.isfinite(ratio) or abs(ratio - 1) > PRICE_TOLERANCE:
        return price, (
            f"Yahoo {price:.4g} against the filing's {filing_price:.4g} "
            f"(ratio {ratio:.3f}; later splits {math.prod(later):g})"
        )
    return price, ""


def _issues(report: ValidationReport) -> str:
    return "; ".join(
        f"{i.check}: {i.message}"
        + (f" (e.g. {', '.join(i.dates[:3])})" if i.dates else "")
        for i in report.issues
    )


def assess(
    ticker: str,
    raw_history: pd.DataFrame,
    filing_price: float,
    fetch_earnings: EarningsFetcher,
) -> Outcome:
    """Decide one company. Earnings are fetched only if its bars pass."""
    history = normalize_history(raw_history, ticker)
    if history.empty:
        return Outcome("no_data", "Yahoo returned no bars (asked twice)")
    first_bar = history["session_date"].min().date()

    price, failure = price_check(history, filing_price)
    if failure:
        return Outcome("price_check", failure, price, first_bar)

    first_session, last_session = expected_range(HISTORY_START, STORE_END)
    dates = history["session_date"]
    bars = history[
        (dates >= pd.Timestamp(HISTORY_START)) & (dates <= pd.Timestamp(EVAL_END))
    ].reset_index(drop=True)
    report = validate_bars(bars, ticker, max(first_session, first_bar), last_session)
    if not report.ok:
        return Outcome("bars", _issues(report), price, first_bar)

    events = normalize_earnings(
        fetch_earnings(ticker), ticker, EARNINGS_START, STORE_END
    )
    # Two releases mapped to one session are one event for every feature.
    events = (
        events.sort_values(["session_date", "release_time"])
        .drop_duplicates("session_date", keep="first")
        .reset_index(drop=True)
    )
    report = validate_earnings(
        events,
        ticker,
        max(EARNINGS_START, first_bar),
        last_session,
        gap_sessions=POOL_EARNINGS_GAPS,
    )
    if not report.ok:
        return Outcome("earnings", _issues(report), price, first_bar)
    return Outcome("kept", "", price, first_bar, bars, events)


def _empty(answer: pd.DataFrame | None) -> bool:
    return answer is None or len(answer) == 0


def asked_twice(fetcher, pause: float = CONFIRM_PAUSE):
    """`fetcher`, asked once more after `pause` when it answers with
    nothing: only two empty answers count as Yahoo having no data."""

    def call(*args):
        answer = fetcher(*args)
        if _empty(answer):
            log.info("%s: empty answer; asking again in %.0fs", args[0], pause)
            time.sleep(pause)
            answer = fetcher(*args)
        return answer

    return call


def failed_checks(detail: str) -> set[str]:
    """The check names in an outcome's detail ("check: message; ...")."""
    return set(re.findall(r"(?:^|; )([a-z_]+): ", detail or ""))


def redecided(attempt) -> bool:
    """Lost on earnings under the five stocks' gap rule, on the gap or
    duplicate checks alone, and not yet decided again."""
    earlier = attempt.get("earlier")
    return (
        attempt["status"] == "earnings"
        and (earlier is None or pd.isna(earlier))
        and bool(failed_checks(attempt["detail"]))
        and failed_checks(attempt["detail"]) <= REDECIDED_CHECKS
    )


def to_attempt(tickers: pd.DataFrame, attempts: pd.DataFrame) -> pd.DataFrame:
    """The rows of `tickers` still to try, with `earlier` set ("status:
    detail") for a company decided once more under the pool's gap rule.

    A company tried with the same ticker is done, unless `redecided`. A new
    ticker for a company already tried is allowed once, and only to correct
    a hand-set ticker that failed the price check (§2.2); anything else is
    refused.
    """
    unresolved = tickers[tickers["ticker"] == ""]
    if len(unresolved):
        raise ValueError(f"companies without a ticker: {list(unresolved['isin'])}")
    again = {
        (a["isin"], a["ticker"]): f"{a['status']}: {a['detail']}"
        for a in attempts.to_dict("records")
        if redecided(a)
    }
    done = set(zip(attempts["isin"], attempts["ticker"], strict=True)) - set(again)
    todo, refused = [], []
    for row in tickers.itertuples(index=False):
        if (row.isin, row.ticker) in again:
            todo.append({**row._asdict(), "earlier": again[(row.isin, row.ticker)]})
            continue
        if (row.isin, row.ticker) in done:
            continue
        before = attempts[attempts["isin"] == row.isin]
        correctable = len(before) == 0 or (
            len(before) == 1
            and before["source"].iloc[0] == "override"
            and before["status"].iloc[0] == "price_check"
            and row.source == "override"
        )
        if correctable:
            todo.append({**row._asdict(), "earlier": ""})
        else:
            refused.append(row)
    if refused:
        raise ValueError(
            "tickers changed for companies that cannot be tried again (only "
            "one correction of a hand-set ticker that failed the price check): "
            + ", ".join(f"{r.isin} → {r.ticker}" for r in refused)
        )
    return pd.DataFrame(todo, columns=[*tickers.columns, "earlier"])


def ensure_schema(engine: Engine) -> None:
    """Adds `earlier` to a `pool_attempts` made before it existed."""
    with engine.begin() as conn:
        conn.execute(
            text("ALTER TABLE pool_attempts ADD COLUMN IF NOT EXISTS earlier text")
        )


def load_attempts(engine: Engine) -> pd.DataFrame:
    with engine.connect() as conn:
        return pd.read_sql(select(pool_attempts), conn)


def _record(engine: Engine, row, outcome: Outcome, filing_price: float, run_id: int):
    """One company's try and, if kept, its rows: one transaction."""
    values = {
        "source": row.source,
        "stratum": row.stratum,
        "status": outcome.status,
        "detail": outcome.detail,
        "filing_price": filing_price,
        "yahoo_price": outcome.yahoo_price,
        "first_bar": outcome.first_bar,
        "bars": len(outcome.bars),
        "events": len(outcome.events),
        "ingestion_run_id": run_id,
    }
    with engine.begin() as conn:
        if outcome.status == "kept":
            upsert_rows(conn, pool_daily_bars, outcome.bars, run_id)
            upsert_rows(conn, pool_earnings_events, outcome.events, run_id)
        if row.earlier:  # decided once more: the first decision is kept
            conn.execute(
                update(pool_attempts)
                .where(
                    pool_attempts.c.isin == row.isin,
                    pool_attempts.c.ticker == row.ticker,
                )
                .values(earlier=row.earlier, **values)
            )
        else:
            conn.execute(
                insert(pool_attempts).values(isin=row.isin, ticker=row.ticker, **values)
            )


def ingest_pool(
    engine: Engine,
    tickers: pd.DataFrame,
    filing_prices: pd.Series,
    limit: int | None = None,
    today: date | None = None,
    fetch: Fetcher = fetch_history,
    fetch_earnings: EarningsFetcher = fetch_earnings_dates,
    pause: float = PAUSE,
    confirm_pause: float = CONFIRM_PAUSE,
) -> pd.DataFrame:
    """Try every company of `tickers` not yet tried (at most `limit`), and
    return the new `pool_attempts` rows. A fetch that raises (rate limit,
    network) stops the run; what was decided before it stays, and the next
    run resumes from there."""
    ensure_schema(engine)
    todo = to_attempt(tickers, load_attempts(engine))
    if limit is not None:
        todo = todo.head(limit)
    if todo.empty:
        return todo
    end = today or date.today()  # exclusive: no partial session
    run_id = _start_run(engine, list(todo["ticker"]), FETCH_START, end)
    fetch = asked_twice(fetch, confirm_pause)
    fetch_earnings = asked_twice(fetch_earnings, confirm_pause)
    rows = 0
    try:
        for i, row in enumerate(todo.itertuples(index=False)):
            if i:
                time.sleep(pause)
            filing_price = float(filing_prices[row.isin])
            try:
                raw = fetch(row.ticker, FETCH_START, end)
                outcome = assess(row.ticker, raw, filing_price, fetch_earnings)
            except Exception as exc:
                raise RuntimeError(
                    f"fetching {row.ticker} ({row.isin}) failed: {exc!r}"
                ) from exc
            _record(engine, row, outcome, filing_price, run_id)
            rows += len(outcome.bars) + len(outcome.events)
            log.info(
                "%d/%d %s %s: %s %s",
                i + 1,
                len(todo),
                row.ticker,
                row.isin,
                outcome.status,
                outcome.detail,
            )
    except BaseException as exc:  # Ctrl-C too: never left "running"
        _finish_run(
            engine, run_id, "failed", error=str(exc) or repr(exc), rows_upserted=rows
        )
        raise
    _finish_run(engine, run_id, "succeeded", rows_upserted=rows)
    attempts = load_attempts(engine)
    return attempts[attempts["ingestion_run_id"] == run_id]
