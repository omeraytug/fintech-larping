"""The real Kronos-small checkpoint (`make test-kronos`).

Needs the kronos group and the pinned checkpoints (`make kronos-download`).
Runs on the GPU if there is one, else (slowly) on the CPU. Not part of
`make check` or CI.
"""

import sys
from datetime import date

import numpy as np
import pytest

from fintech_larper.evaluation.runner import generate_forecasts
from fintech_larper.evaluation.walk_forward import forecast_origins
from fintech_larper.models.kronos import N_SAMPLES, KronosForecaster, import_vendored
from tests.factories import stock_frame

pytestmark = pytest.mark.kronos
pytest.importorskip("torch")
pytest.importorskip("einops")

H = 20


@pytest.fixture(scope="module")
def model() -> KronosForecaster:
    m = KronosForecaster()
    m.fit(stock_frame())
    return m


def test_vendored_import_leaves_sys_path_alone() -> None:
    before = list(sys.path)
    package = import_vendored()
    assert sys.path == before  # upstream appends "../"; it must not stick
    assert package.Kronos and package.KronosPredictor


def test_weights_are_in_eval_mode(model) -> None:
    predictor = model._model().predictor
    assert not predictor.model.training and not predictor.tokenizer.training


def test_paths_shape_values_and_determinism(model) -> None:
    frame = stock_frame()
    paths = model.predict(frame, H)
    assert paths.shape == (N_SAMPLES, H) and np.isfinite(paths).all()
    last = frame["close"].iloc[-1]
    assert 0.8 * last < np.median(paths[:, 0]) < 1.2 * last
    assert np.array_equal(paths, model.predict(frame, H))


def test_future_rows_do_not_change_earlier_forecasts(model) -> None:
    frame = stock_frame()
    origins = forecast_origins(frame.index, date(2024, 5, 24), date(2024, 6, 28), H)
    cut = origins[len(origins) // 2]
    poisoned = frame.copy()
    poisoned.loc[poisoned.index > cut] *= 3.0

    clean, _ = generate_forecasts(model, frame, origins)
    dirty, _ = generate_forecasts(model, poisoned, origins)

    before = clean["origin_date"] <= cut
    assert np.array_equal(
        np.stack(clean.loc[before, "samples"]), np.stack(dirty.loc[before, "samples"])
    )
