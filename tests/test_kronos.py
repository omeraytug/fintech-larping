"""Kronos wrapper with a fake backend: no torch, no checkpoint."""

import subprocess
import sys
from datetime import date

import numpy as np
import pandas as pd
import pytest

from fintech_larper.calendar import next_sessions
from fintech_larper.config import QUANTILES
from fintech_larper.evaluation.runner import generate_forecasts, run_config
from fintech_larper.evaluation.walk_forward import forecast_origins
from fintech_larper.models import MODELS
from fintech_larper.models.kronos import (
    CONTEXT,
    N_SAMPLES,
    KronosForecaster,
    check_vendored,
    context_seed,
)
from fintech_larper.models.quantiles import sample_quantiles
from tests.factories import stock_frame

H = 20
TRAIN_END, EVAL_END = date(2024, 4, 30), date(2024, 6, 28)


class FakeBackend:
    """Random-walk paths from the last close, seeded like the real backend;
    records every call."""

    def __init__(self, scale: float = 0.01) -> None:
        self.calls: list[tuple[pd.DataFrame, pd.DatetimeIndex, int, int]] = []
        self.scale = scale

    def sample(self, context, horizon_dates, n, seed) -> np.ndarray:
        self.calls.append((context.copy(), horizon_dates, n, seed))
        rng = np.random.default_rng(seed)
        steps = rng.normal(0, self.scale, (n, len(horizon_dates)))
        return context["close"].iloc[-1] * np.exp(np.cumsum(steps, axis=1))


@pytest.fixture(scope="module")
def long_frame() -> pd.DataFrame:
    return stock_frame(date(2021, 1, 4), date(2024, 7, 1))  # > 512 sessions (capacity)


def test_registered_as_a_frozen_sample_model() -> None:
    assert MODELS["kronos-base"] is KronosForecaster
    assert KronosForecaster.refit_every is None
    assert KronosForecaster.output == "samples"


def test_vendored_code_is_unmodified() -> None:
    check_vendored()  # sha256 of every vendored file; no torch needed


def test_importing_the_models_does_not_need_torch() -> None:
    code = (
        "import sys, fintech_larper.models, fintech_larper.cli; "
        "bad = {'torch', 'model', 'einops'} & set(sys.modules); "
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_context_is_the_last_40_bars_with_all_columns(long_frame) -> None:
    backend = FakeBackend()
    paths = KronosForecaster(backend).predict(long_frame, H)

    ((context, dates, n, _),) = backend.calls
    assert CONTEXT == 40  # the paper's daily lookback (spec §3)
    pd.testing.assert_frame_equal(context, long_frame.iloc[-CONTEXT:])
    assert list(context.columns) == ["open", "high", "low", "close"]
    assert n == N_SAMPLES and paths.shape == (N_SAMPLES, H)


def test_short_history_is_used_whole() -> None:
    frame = stock_frame().iloc[: CONTEXT - 10]
    backend = FakeBackend()
    KronosForecaster(backend).predict(frame, H)
    assert len(backend.calls[0][0]) == len(frame)


def test_future_dates_are_the_next_exchange_sessions(long_frame) -> None:
    backend = FakeBackend()
    history = long_frame.iloc[:-H]
    KronosForecaster(backend).predict(history, H)
    dates = backend.calls[0][1]
    # The test frame is built from XNYS sessions, so the calendar's next
    # sessions are exactly the frame's next rows, without reading them.
    assert list(dates) == list(long_frame.index[-H:])
    assert list(dates) == list(next_sessions(history.index[-1], H))


def test_seed_depends_on_the_context_only(long_frame) -> None:
    a = long_frame.iloc[-CONTEXT:]
    assert context_seed(a) == context_seed(a.copy())
    assert context_seed(a) != context_seed(long_frame.iloc[-CONTEXT - 1 : -1])
    other_stock = a.assign(close=a["close"] * 1.0001)
    assert context_seed(a) != context_seed(other_stock)


def test_config_records_the_fixed_settings() -> None:
    config = run_config(KronosForecaster(FakeBackend()))
    assert config["checkpoint"] == "NeoQuasar/Kronos-base"
    assert config["revision"] and config["tokenizer_revision"]
    assert config["sampling"] == {"T": 1.0, "top_k": 0, "top_p": 1.0}
    assert config["context"] == 40 and config["max_context"] == 512
    assert config["n_samples"] == N_SAMPLES
    assert config["output"] == "samples" and "linear" in config["sample_quantiles"]


def test_runner_turns_samples_into_quantiles_and_keeps_them(long_frame) -> None:
    origins = forecast_origins(long_frame.index, TRAIN_END, EVAL_END, H)[:5]
    df, stats = generate_forecasts(KronosForecaster(FakeBackend()), long_frame, origins)

    assert len(df) == len(origins) * H
    samples = np.stack(df["samples"])
    assert samples.shape == (len(df), N_SAMPLES) and samples.dtype == np.float32
    q = np.stack(df["quantiles"])
    assert q.shape == (len(df), len(QUANTILES))
    first = df[df["origin_date"] == origins[0]]
    paths = np.stack(first["samples"]).T.astype(float)  # (n, horizon)
    assert np.allclose(np.stack(first["quantiles"]), sample_quantiles(paths))
    assert stats.crossed_quantiles == 0 and stats.nonpositive_samples == 0


def test_nonpositive_samples_are_counted_not_fatal(long_frame) -> None:
    class Wild(FakeBackend):
        def sample(self, context, horizon_dates, n, seed):
            paths = super().sample(context, horizon_dates, n, seed)
            paths[0, :] = -1.0  # one absurd path; the quantiles stay positive
            return paths

    origins = forecast_origins(long_frame.index, TRAIN_END, EVAL_END, H)[:2]
    _, stats = generate_forecasts(KronosForecaster(Wild()), long_frame, origins)
    assert stats.nonpositive_samples == 2 * H


def test_future_rows_do_not_change_earlier_forecasts(long_frame) -> None:
    origins = forecast_origins(long_frame.index, TRAIN_END, EVAL_END, H)
    cut = origins[len(origins) // 2]
    poisoned = long_frame.copy()
    poisoned.loc[poisoned.index > cut] *= 3.0

    clean, _ = generate_forecasts(KronosForecaster(FakeBackend()), long_frame, origins)
    dirty, _ = generate_forecasts(KronosForecaster(FakeBackend()), poisoned, origins)

    before = clean["origin_date"] <= cut
    assert np.array_equal(
        np.stack(clean.loc[before, "samples"]), np.stack(dirty.loc[before, "samples"])
    )


def test_hardware_names_the_device() -> None:
    pytest.importorskip("torch")
    assert "torch" in KronosForecaster(FakeBackend()).hardware()
