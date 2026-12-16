"""Stored forecasts in memory, for models built from them (no database)."""

from datetime import date

import numpy as np
import pandas as pd

from fintech_larper.evaluation.metrics import QUANTILE_COLUMNS
from fintech_larper.evaluation.runner import generate_forecasts
from fintech_larper.evaluation.walk_forward import forecast_origins
from tests.factories import stock_frame

TICKER = "TEST"


def frame(seed: int = 0, end: date = date(2024, 12, 31)) -> pd.DataFrame:
    return stock_frame(date(2024, 1, 2), end, seed=seed)


def origins_of(history: pd.DataFrame) -> pd.DatetimeIndex:
    return forecast_origins(history.index, date(2024, 4, 30), history.index[-1].date())


def as_stored(df: pd.DataFrame, model: str, ticker: str = TICKER) -> pd.DataFrame:
    """A `generate_forecasts` frame in the layout of `report.load_forecasts`."""
    df = df.drop(columns=["native", "samples"], errors="ignore")
    q = pd.DataFrame(np.stack(df.pop("quantiles").to_numpy()), columns=QUANTILE_COLUMNS)
    return pd.concat([df.reset_index(drop=True), q], axis=1).assign(
        model=model, ticker=ticker
    )


def stored_forecasts(history: pd.DataFrame, classes, origins=None) -> pd.DataFrame:
    """Every model of `classes` run over `history`, as stored rows."""
    origins = origins_of(history) if origins is None else origins
    parts = []
    for cls in classes:
        df, _ = generate_forecasts(cls(), history, origins)
        parts.append(as_stored(df, cls.name))
    return pd.concat(parts, ignore_index=True)


def run_derived(model_cls, history: pd.DataFrame, stored: pd.DataFrame, **kwargs):
    """A derived model through the ordinary walk-forward, as the runner runs
    it: `use_stored` first, then `generate_forecasts`."""
    model = model_cls()
    model.use_stored(stored)
    origins = kwargs.pop("origins", None)
    origins = origins_of(history) if origins is None else origins
    return generate_forecasts(model, history, origins, **kwargs)


def quantiles(df: pd.DataFrame) -> np.ndarray:
    return np.stack(df["quantiles"].to_numpy())
