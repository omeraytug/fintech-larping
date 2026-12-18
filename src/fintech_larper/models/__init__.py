"""Forecasting models behind one `Forecaster` interface."""

from fintech_larper.models.base import Forecaster
from fintech_larper.models.baselines import (
    ArimaForecaster,
    DriftForecaster,
    NaiveForecaster,
    VolScaledNaiveForecaster,
)
from fintech_larper.models.combination import Combo3
from fintech_larper.models.kronos import KronosForecaster
from fintech_larper.models.kronos_ft import KronosFineTunedForecaster
from fintech_larper.models.recalibration import (
    CloseVolEarningsACI,
    Combo3ACI,
    TimesFM3ACI,
    XGBoostACI,
)
from fintech_larper.models.timesfm import TimesFM3Forecaster
from fintech_larper.models.vol_baselines import (
    CloseVolEarningsForecaster,
    GarmanKlassEarningsForecaster,
    GjrGarchEarningsForecaster,
    HarEarningsForecaster,
)
from fintech_larper.models.xgb import XGBoostForecaster
from fintech_larper.models.xgb_earn import (
    XGBoostEarnEarlyForecaster,
    XGBoostEarnForecaster,
)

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
        CloseVolEarningsForecaster,
        GarmanKlassEarningsForecaster,
        HarEarningsForecaster,
        GjrGarchEarningsForecaster,
        XGBoostEarnForecaster,
        XGBoostEarnEarlyForecaster,
        # Built from stored forecasts (docs/COMBINATION_SPEC.md).
        Combo3,
        XGBoostACI,
        CloseVolEarningsACI,
        TimesFM3ACI,
        Combo3ACI,
    )
}

__all__ = ["MODELS", "Forecaster"]
