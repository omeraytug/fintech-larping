"""The real TimesFM-3 checkpoint (`make test-timesfm`).

Needs the timesfm group and the pinned checkpoint (`make timesfm-download`).
Runs on the GPU if there is one, else on the CPU. Not part of `make check`
or CI.
"""

from datetime import date

import numpy as np
import pytest

from fintech_larper.evaluation.runner import generate_forecasts
from fintech_larper.evaluation.walk_forward import forecast_origins
from fintech_larper.models.timesfm import DECILES, TimesFM3Forecaster
from tests.factories import stock_frame

pytestmark = pytest.mark.timesfm
pytest.importorskip("torch")
pytest.importorskip("timesfm3")

H = 20


@pytest.fixture(scope="module")
def model() -> TimesFM3Forecaster:
    return TimesFM3Forecaster()


def test_forecast_shape_and_values(model) -> None:
    frame = stock_frame()
    model.fit(frame)
    q = model.predict(frame, H)
    assert q.shape == (H, len(DECILES))
    assert np.isfinite(q).all() and (q > 0).all()
    last = frame["close"].iloc[-1]
    assert 0.8 * last < q[0, DECILES.index(0.5)] < 1.2 * last


def test_forecasts_are_deterministic(model) -> None:
    frame = stock_frame()
    assert np.array_equal(model.predict(frame, H), model.predict(frame, H))


def test_future_rows_do_not_change_earlier_forecasts(model) -> None:
    frame = stock_frame()
    origins = forecast_origins(frame.index, date(2024, 5, 15), date(2024, 6, 28), H)
    cut = origins[len(origins) // 2]
    poisoned = frame.copy()
    poisoned.loc[poisoned.index > cut] *= 3.0

    clean, _ = generate_forecasts(model, frame, origins)
    dirty, _ = generate_forecasts(model, poisoned, origins)

    before = clean["origin_date"] <= cut
    assert np.array_equal(
        np.stack(clean.loc[before, "native"]), np.stack(dirty.loc[before, "native"])
    )
