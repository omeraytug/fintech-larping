"""Forecasting models behind one `Forecaster` interface."""

from fintech_larper.models.base import Forecaster
from fintech_larper.models.baselines import (
    ArimaForecaster,
    DriftForecaster,
    NaiveForecaster,
)

MODELS: dict[str, type[Forecaster]] = {
    cls.name: cls for cls in (NaiveForecaster, DriftForecaster, ArimaForecaster)
}

__all__ = ["MODELS", "Forecaster"]
