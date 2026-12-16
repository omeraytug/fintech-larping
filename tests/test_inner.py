"""The inner check of the volatility baselines (VOL_BASELINES_SPEC.md §6, D15)
and its data cut."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from fintech_larper.calendar import xnys_sessions
from fintech_larper.config import MAX_HORIZON
from fintech_larper.data.ingest import normalize_history
from fintech_larper.data.inputs import add_v3_columns, load_inputs_until, read_until
from fintech_larper.evaluation import inner
from fintech_larper.evaluation.metrics import crps_from_quantiles
from fintech_larper.models.baselines import VolScaledNaiveForecaster
from fintech_larper.models.vol_baselines import (
    CloseVolEarningsForecaster,
    HarEarningsForecaster,
)
from tests.factories import (
    earnings_sessions,
    market_frame,
    raw_yfinance_history,
    stock_frame,
)

CUT = date(2021, 12, 31)


# --- The data cut ---------------------------------------------------------------


@pytest.fixture
def snapshot_files(tmp_path):
    """Bars, market and earnings files that run past the cut, in the
    snapshots' layouts."""
    start, end = date(2019, 1, 2), date(2022, 6, 30)
    bars = normalize_history(raw_yfinance_history(start, end), "TEST")
    sessions = pd.DatetimeIndex(bars["session_date"])
    events = pd.DataFrame(
        {"ticker": "TEST", "session_date": earnings_sessions(start, end)}
    )
    paths = {}
    for name, frame in (
        ("bars", bars),
        ("market", market_frame(sessions)),
        ("earnings", events),
    ):
        paths[name] = tmp_path / f"{name}.parquet"
        frame.to_parquet(paths[name])
    return paths, bars, sessions, events


def test_read_until_drops_later_rows(snapshot_files) -> None:
    paths, bars, _, _ = snapshot_files
    got = read_until(paths["bars"], CUT)
    assert got["session_date"].max() == pd.Timestamp("2021-12-31")
    pd.testing.assert_frame_equal(
        got.reset_index(drop=True),
        bars[bars["session_date"] <= pd.Timestamp(CUT)].reset_index(drop=True),
        check_dtype=False,
    )
    with pytest.raises(ValueError, match="no rows"):
        read_until(paths["bars"], date(2010, 1, 1))


def test_load_inputs_until_equals_the_full_inputs_cut(snapshot_files) -> None:
    """Cutting before the V3 columns are built changes no kept row: each
    row's earnings timing depends only on events up to it."""
    paths, bars, sessions, events = snapshot_files
    got, got_events, hashes = load_inputs_until(
        CUT, paths["bars"], paths["market"], paths["earnings"]
    )
    full = add_v3_columns(bars, market_frame(sessions), events)
    full = full[full["session_date"] <= pd.Timestamp(CUT)]
    assert got["session_date"].max() <= pd.Timestamp(CUT)
    assert got_events["session_date"].max() <= pd.Timestamp(CUT)
    columns = ["session_date", "close", "earn_since", "earn_next", "vix_close"]
    pd.testing.assert_frame_equal(
        got[columns].reset_index(drop=True),
        full[columns].reset_index(drop=True),
        check_dtype=False,
    )
    assert set(hashes) == {"bars", "market", "earnings"}


# --- Origins ---------------------------------------------------------------------


def test_inner_origins_follow_the_v1_inner_split() -> None:
    sessions = pd.DatetimeIndex(xnys_sessions(date(2016, 1, 4), CUT))
    origins = inner.inner_origins(sessions)
    assert origins[0] == pd.Timestamp("2020-06-30")
    first_targets = sessions[sessions > origins[0]][:MAX_HORIZON]
    assert first_targets[0] == pd.Timestamp("2020-07-01")
    last = sessions.get_loc(origins[-1])
    assert sessions[last + MAX_HORIZON] == pd.Timestamp("2021-12-31")
    assert len(origins) == 361  # as in the XGBoost inner validation


def test_frames_past_the_cut_are_refused() -> None:
    frame = stock_frame(date(2021, 6, 1), date(2022, 2, 1), input_version="V3")
    with pytest.raises(ValueError, match="cut the frame first"):
        inner.inner_forecasts(CloseVolEarningsForecaster, {"TEST": frame})


# --- Forecasts and scores ------------------------------------------------------


@pytest.fixture(scope="module")
def frames() -> dict[str, pd.DataFrame]:
    return {
        f"S{seed}": stock_frame(
            date(2016, 1, 4), date(2022, 1, 1), seed=seed, input_version="V3"
        )
        for seed in (0, 1)
    }


@pytest.fixture(scope="module")
def scored(frames) -> tuple[pd.DataFrame, dict]:
    return inner.inner_forecasts(CloseVolEarningsForecaster, frames)


def test_inner_forecasts_cover_every_origin_and_horizon(frames, scored) -> None:
    s, counts = scored
    n = len(inner.inner_origins(frames["S0"].index))
    assert len(s) == 2 * n * MAX_HORIZON == counts["forecasts"]
    assert (s["model"] == "cc60-earn").all()
    assert s["target_date"].max() <= pd.Timestamp(CUT)
    assert s["origin_date"].min() == pd.Timestamp("2020-06-30")


def test_inner_scores_match_a_direct_forecast(frames, scored) -> None:
    """One origin by hand: the model sees rows up to the origin only, and
    the score uses the close at the target."""
    s, _ = scored
    frame = frames["S1"]
    origin = pd.Timestamp("2021-03-15")
    forecast = CloseVolEarningsForecaster().predict(frame.loc[:origin], MAX_HORIZON)
    pos = frame.index.get_loc(origin)
    h = 5
    actual = frame["close"].iloc[pos + h]
    p_t = frame["close"].iloc[pos]
    want = crps_from_quantiles(
        np.array([100 * np.log(actual / p_t)]),
        100 * np.log(forecast[h - 1][None, :] / p_t),
    )[0]
    row = s[(s["ticker"] == "S1") & (s["origin_date"] == origin) & (s["horizon"] == h)]
    assert row["crps"].iloc[0] == pytest.approx(want)


def test_refits_follow_the_model_schedule(frames) -> None:
    one = {"S0": frames["S0"]}
    _, counts = inner.inner_forecasts(HarEarningsForecaster, one)
    n = len(inner.inner_origins(frames["S0"].index))
    assert counts["fits"] == -(-n // HarEarningsForecaster.refit_every)


def test_inner_check_summary(frames) -> None:
    events = pd.concat(
        [
            pd.DataFrame({"ticker": t, "session_date": f.index[f["earn_since"] == 0]})
            for t, f in frames.items()
        ]
    )
    summary = inner.inner_check(
        [VolScaledNaiveForecaster, CloseVolEarningsForecaster],
        frames,
        "naive-vol60",
        events,
    )
    rows = {(r["model"], r["horizon"]): r for r in summary["relative_crps"]}
    assert rows[("naive-vol60", "h1-20")]["estimate"] == pytest.approx(1.0)
    cc = rows[("cc60-earn", "h1-20")]
    assert cc["lo"] <= cc["estimate"] <= cc["hi"]
    assert {r["window"] for r in summary["relative_crps_by_window"]} == {
        "with release",
        "without release",
    }
    assert summary["first_origin"] == "2020-06-30"
    assert summary["last_target"] == "2021-12-31"
    assert set(summary["counts"]) == {"naive-vol60", "cc60-earn"}
    with pytest.raises(ValueError, match="baseline"):
        inner.inner_check([CloseVolEarningsForecaster], frames, "naive-vol60")
