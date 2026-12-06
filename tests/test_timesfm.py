"""TimesFM-3 wrapper with a fake backend: no torch, no checkpoint."""

import subprocess
import sys
from datetime import date

import numpy as np
import pandas as pd
import pytest

from fintech_larper.config import MEDIAN_INDEX, QUANTILES
from fintech_larper.evaluation.runner import generate_forecasts, run_config
from fintech_larper.evaluation.walk_forward import forecast_origins
from fintech_larper.models import MODELS
from fintech_larper.models.timesfm import DECILES, TimesFM3Forecaster
from tests.factories import stock_frame

H = 20
TRAIN_END, EVAL_END = date(2024, 4, 30), date(2024, 6, 28)


class FakeBackend:
    """Deciles of a random walk around the last log close; records inputs."""

    def __init__(self, cross: bool = False) -> None:
        self.contexts: list[np.ndarray] = []
        self.cross = cross

    def forecast(self, context: np.ndarray, horizon: int) -> np.ndarray:
        self.contexts.append(context.copy())
        z = np.linspace(-1.28, 1.28, len(DECILES))
        steps = np.sqrt(np.arange(1, horizon + 1))[:, None]
        out = context[-1] + 0.01 * steps * z
        if self.cross:
            out[0, [0, 1]] = out[0, [1, 0]]
        return out


@pytest.fixture
def frame() -> pd.DataFrame:
    return stock_frame()


def test_registered_with_its_schedule_and_levels() -> None:
    assert MODELS["timesfm3"] is TimesFM3Forecaster
    assert TimesFM3Forecaster.refit_every is None
    assert TimesFM3Forecaster.native_levels == DECILES


def test_importing_the_models_does_not_need_torch() -> None:
    code = (
        "import sys, fintech_larper.models, fintech_larper.cli; "
        "bad = {'torch', 'timesfm3'} & set(sys.modules); "
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_context_is_the_log_close_up_to_the_origin(frame) -> None:
    backend = FakeBackend()
    model = TimesFM3Forecaster(backend)
    q = model.predict(frame, H)

    (context,) = backend.contexts
    assert np.array_equal(context, np.log(frame["close"].to_numpy()))
    assert q.shape == (H, len(DECILES))
    # The deciles come back as prices; the median is the backend's median.
    assert q[:, DECILES.index(0.5)] == pytest.approx(frame["close"].iloc[-1])


def test_fit_does_not_train(frame) -> None:
    backend = FakeBackend()
    model = TimesFM3Forecaster(backend)
    model.fit(frame)
    assert backend.contexts == []


def test_config_records_the_fixed_settings() -> None:
    config = run_config(TimesFM3Forecaster(FakeBackend()))
    assert config["revision"] and config["library_version"] == "3.0.2"
    assert config["inputs"] == ["close"] and config["space"] == "log"
    assert config["settings"]["make_positive"] is False
    assert config["settings"]["sort_quantiles"] is False
    assert config["native_levels"] == list(DECILES)
    assert "normal score" in config["quantile_mapping"]


def test_runner_maps_deciles_and_keeps_them(frame) -> None:
    origins = forecast_origins(frame.index, TRAIN_END, EVAL_END, H)
    df, stats = generate_forecasts(TimesFM3Forecaster(FakeBackend()), frame, origins)

    assert len(df) == len(origins) * H
    q = np.stack(df["quantiles"])
    native = np.stack(df["native"])
    assert q.shape[1] == len(QUANTILES) and native.shape[1] == len(DECILES)
    assert (np.diff(q, axis=1) > 0).all()
    for tau in (0.1, 0.5, 0.9):
        assert np.array_equal(q[:, QUANTILES.index(tau)], native[:, DECILES.index(tau)])
    assert np.array_equal(df["point"], q[:, MEDIAN_INDEX])
    # The 95% interval extends beyond the native 80% one.
    assert (q[:, 0] < native[:, 0]).all() and (q[:, -1] > native[:, -1]).all()
    assert stats.crossed_quantiles == 0


def test_crossings_are_counted_on_the_native_output(frame) -> None:
    origins = forecast_origins(frame.index, TRAIN_END, EVAL_END, H)
    model = TimesFM3Forecaster(FakeBackend(cross=True))
    df, stats = generate_forecasts(model, frame, origins)
    assert stats.crossed_quantiles == len(origins)
    assert all((np.diff(n) >= 0).all() for n in df["native"])


def test_future_rows_do_not_change_earlier_forecasts(frame) -> None:
    origins = forecast_origins(frame.index, TRAIN_END, EVAL_END, H)
    cut = origins[len(origins) // 2]
    poisoned = frame.copy()
    poisoned.loc[poisoned.index > cut] *= 3.0

    clean, _ = generate_forecasts(TimesFM3Forecaster(FakeBackend()), frame, origins)
    dirty, _ = generate_forecasts(TimesFM3Forecaster(FakeBackend()), poisoned, origins)

    before = clean["origin_date"] <= cut
    assert np.array_equal(
        np.stack(clean.loc[before, "quantiles"]),
        np.stack(dirty.loc[before, "quantiles"]),
    )
    assert not np.array_equal(
        np.stack(clean.loc[~before, "quantiles"]),
        np.stack(dirty.loc[~before, "quantiles"]),
    )


def test_hardware_names_the_device() -> None:
    pytest.importorskip("torch")
    assert "torch" in TimesFM3Forecaster(FakeBackend()).hardware()
