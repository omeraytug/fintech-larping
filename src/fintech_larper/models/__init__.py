"""Forecasting models behind one `Forecaster` interface."""

from fintech_larper.models.base import Forecaster
from fintech_larper.models.baselines import (
    ArimaForecaster,
    DriftForecaster,
    NaiveForecaster,
)
from fintech_larper.models.kronos import KronosForecaster
from fintech_larper.models.kronos_ft import KronosFineTunedForecaster
from fintech_larper.models.timesfm import TimesFM3Forecaster

MODELS: dict[str, type[Forecaster]] = {
    cls.name: cls
    for cls in (
        NaiveForecaster,
        DriftForecaster,
        ArimaForecaster,
        TimesFM3Forecaster,
        KronosForecaster,
        KronosFineTunedForecaster,
    )
}

__all__ = ["MODELS", "Forecaster"]
