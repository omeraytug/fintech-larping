"""Pooled models in the runner: one model fit on every stock at each refit."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from fintech_larper.config import SYMBOLS
from fintech_larper.evaluation.runner import generate_forecasts
from fintech_larper.evaluation.walk_forward import forecast_origins, refit_dates
from fintech_larper.models.base import Forecaster
from tests.factories import stock_frame

H = 20


@pytest.fixture(scope="module")
def pool() -> dict[str, pd.DataFrame]:
    return {
        t: stock_frame(date(2024, 1, 2), date(2024, 7, 1), seed=i)
        for i, t in enumerate(SYMBOLS)
    }


def origins_of(frame: pd.DataFrame) -> pd.DatetimeIndex:
    return forecast_origins(frame.index, date(2024, 4, 30), date(2024, 6, 28), H)


class RecordingPooled(Forecaster):
    name = "recording-pooled"
    refit_every = 10
    pooled = True

    def __init__(self) -> None:
        self.fits: list[dict[str, pd.DataFrame]] = []

    def fit_pooled(self, histories) -> None:
        self.fits.append(histories)

    def predict(self, history, horizon):
        q = np.linspace(0.9, 1.1, 9) * history["close"].iloc[-1]
        return np.tile(q, (horizon, 1))


def test_runner_fits_pooled_models_on_every_stock_up_to_the_refit(pool) -> None:
    frame = pool["HAE"]
    origins = origins_of(frame)
    m = RecordingPooled()
    generate_forecasts(m, frame, origins, pool=pool)

    refits = refit_dates(origins, m.refit_every)
    assert len(m.fits) == len(refits)
    for histories, refit in zip(m.fits, refits, strict=True):
        assert set(histories) == set(pool)
        for t, history in histories.items():
            pd.testing.assert_frame_equal(history, pool[t].loc[:refit])


def test_runner_needs_the_pool_for_a_pooled_model(pool) -> None:
    frame = pool["HAE"]
    with pytest.raises(ValueError, match="pooled"):
        generate_forecasts(RecordingPooled(), frame, origins_of(frame))
