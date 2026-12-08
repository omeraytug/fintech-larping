"""Forecasting models behind one `Forecaster` interface."""

from fintech_larper.models.base import Forecaster
from fintech_larper.models.baselines import (
    ArimaForecaster,
    DriftForecaster,
    NaiveForecaster,
    VolScaledNaiveForecaster,
)
from fintech_larper.models.kronos import KronosForecaster
from fintech_larper.models.kronos_ft import KronosFineTunedForecaster
from fintech_larper.models.timesfm import TimesFM3Forecaster
from fintech_larper.models.xgb import XGBoostForecaster

MODELS: dict[str, type[Forecaster]] = {
    cls.name: cls
    for cls in (
        NaiveForecaster,
        VolScaledNaiveForecaster,
        DriftForecaster,
        ArimaForecaster,
        TimesFM3Forecaster,
        KronosForecaster,
        KronosFineTunedForecaster,
        XGBoostForecaster,
    )
}

__all__ = ["MODELS", "Forecaster"]
