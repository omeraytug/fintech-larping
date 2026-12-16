"""Model inputs beyond a stock's own bars (V3 spec §2).

V3 adds four columns to each stock's sessions:

* `market_close` and `vix_close`: the S&P 500 and VIX closes of the session;
* `earn_since`: sessions since the stock's last earnings session on or
  before `t` (0 on an earnings session);
* `earn_next`: sessions from `t` to the estimated next earnings session, 0
  if the estimate is on or before `t`.

The next earnings session is estimated from past events only: release dates
are announced just 15–21 sessions ahead (`DATA.md`), so at an origin the
actual date is often not known yet. With `e_1 … e_n` the earnings sessions on
or before `t`, the estimate is the first session on or after `e_{n−3}` + 364
days: the same quarter a year earlier, on the same weekday.

Sessions are counted on the XNYS calendar, the exchange's published
schedule, which carries no price information.
"""

from collections.abc import Mapping
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from fintech_larper.calendar import xnys_sessions
from fintech_larper.config import (
    EARNINGS_SNAPSHOT_PATH,
    EARNINGS_SNAPSHOT_SHA256,
    MARKET_SNAPSHOT_PATH,
    MARKET_SNAPSHOT_SHA256,
    SNAPSHOT_PATH,
    SNAPSHOT_SHA256,
)
from fintech_larper.data.snapshot import content_hash, load_snapshot

# Columns added for V3, in the order of INPUT_COLUMNS["V3"].
MARKET_COLUMNS: Mapping[str, str] = {"^GSPC": "market_close", "^VIX": "vix_close"}
EARNINGS_COLUMNS = ("earn_since", "earn_next")

# e_{n−3} + 364 days: the same quarter a year earlier, on the same weekday.
QUARTERS_BACK = 3
YEAR = pd.Timedelta(days=364)


def earnings_timing(
    sessions: pd.DatetimeIndex, events: pd.DatetimeIndex
) -> pd.DataFrame:
    """`earn_since` and `earn_next` at each session, from the events on or
    before that session only (NaN where too few events exist: one for
    `earn_since`, four for `earn_next`).

    `sessions` and `events` are tz-naive XNYS sessions; `events` are the
    stock's earnings (reaction) sessions.
    """
    sessions = pd.DatetimeIndex(sessions)
    events = pd.DatetimeIndex(events).sort_values()
    if not sessions.is_monotonic_increasing or sessions.has_duplicates:
        raise ValueError("sessions must be sorted and unique")
    if events.has_duplicates:
        raise ValueError("earnings sessions must be unique")
    out = pd.DataFrame(
        {c: np.full(len(sessions), np.nan) for c in EARNINGS_COLUMNS}, index=sessions
    )
    if sessions.empty or events.empty:
        return out

    first = min(sessions[0], events[0])
    # Every estimate is within a year of a session on or before the last one.
    calendar = xnys_sessions(first, sessions[-1] + YEAR + pd.Timedelta(days=7))
    at = calendar.get_indexer(sessions)
    event_at = calendar.get_indexer(events)
    if (at < 0).any() or (event_at < 0).any():
        raise ValueError("sessions and earnings sessions must be XNYS sessions")

    # n: the number of events on or before each session.
    n = events.searchsorted(sessions, side="right")
    known = n >= 1
    out.loc[known, "earn_since"] = at[known] - event_at[n[known] - 1]

    can_estimate = n >= QUARTERS_BACK + 1
    anchor = events[n[can_estimate] - (QUARTERS_BACK + 1)] + YEAR
    estimate_at = calendar.searchsorted(anchor, side="left")
    if (estimate_at >= len(calendar)).any():
        raise ValueError("an estimated earnings session is past the calendar")
    out.loc[can_estimate, "earn_next"] = np.maximum(estimate_at - at[can_estimate], 0)
    return out


def add_v3_columns(
    bars: pd.DataFrame, market: pd.DataFrame, earnings: pd.DataFrame
) -> pd.DataFrame:
    """The bars (long, one row per ticker and session) with the V3 columns.

    Raises if a session lacks a market close or if any earnings column is
    missing: a V3 row must exist wherever a V2 row does (V3 spec §3).
    """
    closes = market.pivot(index="session_date", columns="symbol", values="close")
    missing = set(MARKET_COLUMNS) - set(closes.columns)
    if missing:
        raise ValueError(f"market data lacks {sorted(missing)}")
    closes = closes[list(MARKET_COLUMNS)].rename(columns=MARKET_COLUMNS)
    out = bars.merge(closes, left_on="session_date", right_index=True, how="left")
    gaps = out[list(MARKET_COLUMNS.values())].isna().any(axis=1)
    if gaps.any():
        raise ValueError(f"{int(gaps.sum())} bar sessions have no market close")

    parts = []
    for ticker, rows in out.groupby("ticker", sort=False):
        rows = rows.sort_values("session_date")
        events = earnings.loc[earnings["ticker"] == ticker, "session_date"]
        timing = earnings_timing(pd.DatetimeIndex(rows["session_date"]), events)
        if timing.isna().any().any():
            raise ValueError(
                f"{ticker}: too few earnings events before "
                f"{rows['session_date'].iloc[0].date()} for the V3 columns"
            )
        parts.append(rows.assign(**{c: timing[c].to_numpy() for c in timing}))
    return pd.concat(parts).loc[out.index]


def load_inputs(
    input_version: str,
    bars_path: Path = SNAPSHOT_PATH,
    market_path: Path = MARKET_SNAPSHOT_PATH,
    earnings_path: Path = EARNINGS_SNAPSHOT_PATH,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """The bars a run reads, with every column its input version needs, and
    the content hash of each snapshot read ({"bars": …, plus "market" and
    "earnings" for V3}).

    The frozen bars snapshot is verified against its recorded hash; another
    bars file is accepted and its own hash returned. The market and earnings
    snapshots of V3 are always verified (V3 spec §2).
    """
    expected = SNAPSHOT_SHA256 if bars_path == SNAPSHOT_PATH else None
    bars = load_snapshot(bars_path, expected)
    hashes = {"bars": expected or content_hash(bars)}
    if input_version != "V3":
        return bars, hashes
    market = load_snapshot(market_path, MARKET_SNAPSHOT_SHA256)
    earnings = load_snapshot(earnings_path, EARNINGS_SNAPSHOT_SHA256)
    hashes |= {"market": MARKET_SNAPSHOT_SHA256, "earnings": EARNINGS_SNAPSHOT_SHA256}
    return add_v3_columns(bars, market, earnings), hashes


def read_until(path: Path, until: date) -> pd.DataFrame:
    """The rows of a snapshot with `session_date <= until`. Later rows are
    dropped by the Parquet reader, before any of them reaches pandas."""
    df = pd.read_parquet(path, filters=[("session_date", "<=", pd.Timestamp(until))])
    df["session_date"] = pd.to_datetime(df["session_date"])
    if df.empty:
        raise ValueError(f"{path}: no rows on or before {until}")
    return df


def load_inputs_until(
    until: date,
    bars_path: Path = SNAPSHOT_PATH,
    market_path: Path = MARKET_SNAPSHOT_PATH,
    earnings_path: Path = EARNINGS_SNAPSHOT_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """The V3 bars and the earnings events up to `until` only, for checks
    that must not see later data (an inner split: V1 spec §3).

    Each snapshot is cut on read (`read_until`), so no row after `until` is
    loaded. A row's V3 columns depend only on rows and events up to it
    (spec §5), so they equal those of `load_inputs` on every kept row. The
    content hashes of `load_inputs` need every row; the files' sha256 are
    returned instead, to identify the files read.
    """
    from fintech_larper.models.cache import file_sha256

    bars = read_until(bars_path, until)
    market = read_until(market_path, until)
    earnings = read_until(earnings_path, until)
    hashes = {
        name: file_sha256(path)
        for name, path in (
            ("bars", bars_path),
            ("market", market_path),
            ("earnings", earnings_path),
        )
    }
    return add_v3_columns(bars, market, earnings), earnings, hashes


def load_earnings_snapshot(path: Path = EARNINGS_SNAPSHOT_PATH) -> pd.DataFrame:
    """The frozen earnings events, verified against their recorded hash."""
    return load_snapshot(path, EARNINGS_SNAPSHOT_SHA256)
