"""V3 inputs (V3 spec §2): market closes and earnings timing from past
events only."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from fintech_larper.calendar import xnys_sessions
from fintech_larper.config import INPUT_COLUMNS
from fintech_larper.data.inputs import (
    EARNINGS_COLUMNS,
    add_v3_columns,
    earnings_timing,
    load_inputs,
)
from fintech_larper.data.snapshot import SnapshotMismatchError
from tests.factories import bars, earnings_sessions, market_frame

START, END = date(2023, 1, 3), date(2024, 9, 1)


@pytest.fixture(scope="module")
def sessions() -> pd.DatetimeIndex:
    return xnys_sessions(START, END)


@pytest.fixture(scope="module")
def events() -> pd.DatetimeIndex:
    return earnings_sessions(START, END, seed=3)


def test_v3_columns_extend_v2() -> None:
    assert INPUT_COLUMNS["V3"][:5] == INPUT_COLUMNS["V2"]
    assert INPUT_COLUMNS["V3"][5:] == (
        "market_close",
        "vix_close",
        *EARNINGS_COLUMNS,
    )


def test_earnings_timing_definitions(sessions, events) -> None:
    timing = earnings_timing(sessions, events)
    calendar = xnys_sessions(events[0], END + pd.Timedelta(days=400))
    position = {s: i for i, s in enumerate(calendar)}
    for t in sessions[::7]:
        past = events[events <= t]
        assert timing.at[t, "earn_since"] == position[t] - position[past[-1]]
        anchor = past[-4] + pd.Timedelta(days=364)
        estimate = calendar[calendar >= anchor][0]
        assert timing.at[t, "earn_next"] == max(position[estimate] - position[t], 0)
    # 0 on an earnings session.
    on_event = sessions[sessions.isin(events)]
    assert len(on_event) and (timing.loc[on_event, "earn_since"] == 0).all()


def test_earnings_columns_use_only_events_up_to_each_session(sessions, events) -> None:
    """The V3 spec §5 leakage test: recomputed at every session with the
    events cut at that session, both columns are unchanged."""
    full = earnings_timing(sessions, events)
    for t in sessions:
        cut = earnings_timing(sessions[sessions <= t], events[events <= t])
        pd.testing.assert_series_equal(cut.loc[t], full.loc[t])


def test_a_release_after_the_close_counts_on_the_next_session(sessions) -> None:
    # Earnings sessions are reaction sessions (DATA.md): a release after the
    # close of t is stored on t + 1, so at t it is not yet an event.
    events = earnings_sessions(START, END, seed=0)
    t = sessions[sessions.isin(events)][2]
    before = sessions[sessions.get_loc(t) - 1]
    timing = earnings_timing(sessions, events)
    assert timing.at[t, "earn_since"] == 0
    assert timing.at[before, "earn_since"] > 0


def test_too_few_events_leave_the_columns_empty() -> None:
    sessions = xnys_sessions(date(2024, 1, 2), date(2024, 12, 31))
    events = sessions[[10, 73, 136, 199]]
    timing = earnings_timing(sessions, events)
    assert timing["earn_since"].iloc[:10].isna().all()
    assert timing["earn_since"].iloc[10:].notna().all()
    assert timing["earn_next"].iloc[:199].isna().all()
    assert timing["earn_next"].iloc[199:].notna().all()


def test_estimate_on_or_before_t_gives_zero() -> None:
    sessions = xnys_sessions(date(2023, 1, 3), date(2024, 12, 31))
    # Four quarterly events in 2023, then none: the estimate passes.
    events = sessions[[5, 68, 131, 194]]
    timing = earnings_timing(sessions, events)
    late = timing["earn_next"].iloc[-60:]
    assert (late == 0).all()
    assert (timing["earn_since"].iloc[-60:] > 63).all()


def test_sessions_must_be_exchange_sessions(sessions, events) -> None:
    with pytest.raises(ValueError, match="XNYS sessions"):
        earnings_timing(sessions, events.insert(0, pd.Timestamp("2022-01-01")))


def test_add_v3_columns(sessions, events) -> None:
    stock = bars(START, END)
    market = market_frame(sessions)
    out = add_v3_columns(
        stock, market, pd.DataFrame({"ticker": "TEST", "session_date": events})
    )
    assert len(out) == len(stock)
    pd.testing.assert_frame_equal(out[stock.columns], stock)
    spx = market[market["symbol"] == "^GSPC"].set_index("session_date")["close"]
    np.testing.assert_array_equal(
        out["market_close"], spx.loc[out["session_date"]].to_numpy()
    )
    timing = earnings_timing(pd.DatetimeIndex(out["session_date"]), events)
    np.testing.assert_array_equal(out["earn_next"], timing["earn_next"])


def test_every_session_needs_a_market_close(sessions, events) -> None:
    market = market_frame(sessions)
    market = market.drop(index=market.index[(market["symbol"] == "^VIX")][:1])
    earnings = pd.DataFrame({"ticker": "TEST", "session_date": events})
    with pytest.raises(ValueError, match="no market close"):
        add_v3_columns(bars(START, END), market, earnings)


def test_every_session_needs_four_earlier_events(sessions, events) -> None:
    earnings = pd.DataFrame(
        {"ticker": "TEST", "session_date": events[events >= pd.Timestamp(START)]}
    )
    with pytest.raises(ValueError, match="too few earnings events"):
        add_v3_columns(bars(START, END), market_frame(sessions), earnings)


def test_v3_snapshots_are_verified(tmp_path, sessions) -> None:
    bars_path, market_path = tmp_path / "bars.parquet", tmp_path / "market.parquet"
    bars(START, END).to_parquet(bars_path)
    market_frame(sessions).to_parquet(market_path)
    frame, hashes = load_inputs("V2", bars_path)
    assert set(hashes) == {"bars"}
    with pytest.raises(SnapshotMismatchError, match="does not match"):
        load_inputs("V3", bars_path, market_path=market_path)
