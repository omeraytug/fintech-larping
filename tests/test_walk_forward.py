from datetime import date

import numpy as np
import pandas as pd
import pytest

from fintech_larper.calendar import xnys_sessions
from fintech_larper.config import EVAL_END, HISTORY_START, QUANTILES
from fintech_larper.evaluation.runner import generate_forecasts, iter_forecasts
from fintech_larper.evaluation.walk_forward import (
    forecast_origins,
    iter_windows,
    latest_refit,
    refit_dates,
)
from fintech_larper.models.base import Forecaster
from tests.factories import stock_frame

TRAIN_END, EVAL_END_SMALL, H = date(2024, 3, 28), date(2024, 6, 28), 5


# --- The V1 schedule (spec §3) -----------------------------------------------


def test_v1_origins_match_spec() -> None:
    origins = forecast_origins(xnys_sessions(HISTORY_START, EVAL_END))
    assert len(origins) == 1173
    assert origins[0] == pd.Timestamp("2021-12-31")
    assert origins[-1] == pd.Timestamp("2026-09-03")


def test_v1_refit_schedules_match_spec() -> None:
    origins = forecast_origins(xnys_sessions(HISTORY_START, EVAL_END))
    assert len(refit_dates(origins, 20)) == 59
    assert [d.date().isoformat() for d in refit_dates(origins, 240)] == [
        "2021-12-31",
        "2022-12-14",
        "2023-11-29",
        "2024-11-12",
        "2025-10-29",
    ]
    assert list(refit_dates(origins, None)) == [pd.Timestamp("2021-12-31")]


def test_latest_refit() -> None:
    refits = pd.DatetimeIndex(["2024-01-02", "2024-02-01"])
    assert latest_refit(refits, pd.Timestamp("2024-01-31")) == refits[0]
    assert latest_refit(refits, pd.Timestamp("2024-02-01")) == refits[1]
    with pytest.raises(ValueError):
        latest_refit(refits, pd.Timestamp("2023-12-29"))


# --- Leakage guards ----------------------------------------------------------


def test_windows_never_contain_the_future() -> None:
    frame = stock_frame()
    origins = forecast_origins(frame.index, TRAIN_END, EVAL_END_SMALL, H)
    for w in iter_windows(frame, origins, H):
        assert w.history.index.max() == w.origin
        assert len(w.target_dates) == H
        assert w.target_dates.min() > w.origin
        assert w.history.index.intersection(w.target_dates).empty


def test_windows_are_copies() -> None:
    frame = stock_frame()
    origins = forecast_origins(frame.index, TRAIN_END, EVAL_END_SMALL, H)
    window = next(iter_windows(frame, origins, H))
    window.history.iloc[:, :] = -1.0
    assert (frame.to_numpy() > 0).all()


class SpyForecaster(Forecaster):
    """Records the latest date it was ever shown, in fit and in predict."""

    name = "spy"
    refit_every = 3

    def __init__(self) -> None:
        self.fit_seen: list[pd.Timestamp] = []
        self.predict_seen: list[pd.Timestamp] = []

    def fit(self, history: pd.DataFrame) -> None:
        self.fit_seen.append(history.index.max())

    def predict(self, history: pd.DataFrame, horizon: int) -> np.ndarray:
        self.predict_seen.append(history.index.max())
        last = history["close"].iloc[-1]
        return np.tile(last * np.linspace(0.9, 1.1, len(QUANTILES)), (horizon, 1))


def test_model_sees_only_data_up_to_origin_and_refit_date() -> None:
    frame = stock_frame()
    origins = forecast_origins(frame.index, TRAIN_END, EVAL_END_SMALL, H)
    spy = SpyForecaster()

    df, stats = generate_forecasts(spy, frame, origins, H)

    assert spy.predict_seen == list(origins)
    assert spy.fit_seen == list(refit_dates(origins, 3))
    assert stats.fit_dates == spy.fit_seen
    assert len(df) == len(origins) * H
    assert (df["target_date"] > df["origin_date"]).all()


def test_resume_refits_at_the_same_dates() -> None:
    frame = stock_frame()
    origins = forecast_origins(frame.index, TRAIN_END, EVAL_END_SMALL, H)
    done = frozenset(origins[:7])  # pretend the first 7 origins are stored
    spy = SpyForecaster()

    df, _ = generate_forecasts(spy, frame, origins, H, skip=done)

    assert spy.predict_seen == list(origins[7:])
    # Origin 7 belongs to the refit block starting at origin 6.
    assert spy.fit_seen[0] == origins[6]
    assert set(df["origin_date"]) == set(origins[7:])


# --- Output validation -------------------------------------------------------


class CrossingForecaster(SpyForecaster):
    def predict(self, history: pd.DataFrame, horizon: int) -> np.ndarray:
        q = super().predict(history, horizon)
        q[0, [0, 1]] = q[0, [1, 0]]  # cross the two lowest quantiles at h=1
        return q


def test_crossed_quantiles_are_sorted_and_counted() -> None:
    frame = stock_frame()
    origins = forecast_origins(frame.index, TRAIN_END, EVAL_END_SMALL, H)
    df, stats = generate_forecasts(CrossingForecaster(), frame, origins, H)
    assert stats.crossed_quantiles == len(origins)
    assert all((np.diff(q) >= 0).all() for q in df["quantiles"])


class BrokenForecaster(SpyForecaster):
    def predict(self, history: pd.DataFrame, horizon: int) -> np.ndarray:
        return np.full((horizon, len(QUANTILES)), np.nan)


def test_invalid_output_raises() -> None:
    frame = stock_frame()
    origins = forecast_origins(frame.index, TRAIN_END, EVAL_END_SMALL, H)
    with pytest.raises(ValueError, match="non-finite"):
        generate_forecasts(BrokenForecaster(), frame, origins, H)


# --- Chunked generation (resumable long runs) --------------------------------


def test_chunks_match_one_pass_without_extra_fits() -> None:
    frame = stock_frame()
    origins = forecast_origins(frame.index, TRAIN_END, EVAL_END_SMALL, H)
    whole, whole_stats = generate_forecasts(SpyForecaster(), frame, origins, H)

    spy = SpyForecaster()
    parts = list(iter_forecasts(spy, frame, origins, H, chunk=4))
    assert len(parts) == -(-len(origins) // 4)  # ceil
    assert all(len(df) == 4 * H for df, _ in parts[:-1])
    chunked = pd.concat([df for df, _ in parts], ignore_index=True)
    pd.testing.assert_frame_equal(chunked, whole)
    # The model keeps its fitted state across chunks: refits on schedule only.
    assert spy.fit_seen == list(refit_dates(origins, 3))
    assert sum(len(s.fit_dates) for _, s in parts) == len(whole_stats.fit_dates)
