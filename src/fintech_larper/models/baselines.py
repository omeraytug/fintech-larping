"""Baselines (Decision #5): naive / random walk, drift, ARIMA, and naive with
intervals scaled by recent volatility.

Naive, drift and ARIMA model the **log** close price with statsforecast and
transform the forecast back with exp(). In price space, a variance estimated over
2016-2026 would mix NVDA's $0.02 daily moves with its $3 moves and give
meaningless intervals; log prices keep the scale stable (EDA findings §6, §8).
The Gaussian intervals in log space become log-normal intervals in price
space, and the median maps to exp(mean), so the naive median is exactly the
last close. naive-vol60 computes its Gaussian log-price quantiles directly,
with the same log-normal mapping.
"""

from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd
from statsforecast.models import AutoARIMA, Naive, RandomWalkWithDrift

from fintech_larper.config import QUANTILES
from fintech_larper.models.base import Forecaster

LEVELS = (50, 80, 90, 95)
_Z = np.array([NormalDist().inv_cdf(q) for q in QUANTILES])  # standard normal
# statsforecast interval keys in the order of QUANTILES.
_KEYS = (
    [f"lo-{lv}" for lv in reversed(LEVELS)] + ["mean"] + [f"hi-{lv}" for lv in LEVELS]
)
assert len(_KEYS) == len(QUANTILES)
assert all(
    abs(q - (1 - lv / 100) / 2) < 1e-12
    for q, lv in zip(QUANTILES[:4], reversed(LEVELS), strict=True)
)


def _log_close(history: pd.DataFrame) -> np.ndarray:
    return np.log(history["close"].to_numpy(dtype=float))


def _to_price_quantiles(out: dict, horizon: int) -> np.ndarray:
    log_q = np.column_stack([np.asarray(out[k], dtype=float) for k in _KEYS])
    if log_q.shape != (horizon, len(QUANTILES)):
        raise ValueError(f"unexpected statsforecast output shape {log_q.shape}")
    return np.exp(log_q)


class NaiveForecaster(Forecaster):
    """P̂(t+h) = P(t); interval width grows with √h."""

    name = "naive"

    def config(self) -> dict[str, Any]:
        return {"library": "statsforecast", "space": "log", "levels": list(LEVELS)}

    def predict(self, history: pd.DataFrame, horizon: int) -> np.ndarray:
        out = Naive().forecast(_log_close(history), h=horizon, level=list(LEVELS))
        return _to_price_quantiles(out, horizon)


class VolScaledNaiveForecaster(Forecaster):
    """Naive with Gaussian intervals scaled by the last 60 sessions'
    volatility (V1 spec §3): median P(t), quantile τ at horizon h
    P(t)·exp(z_τ·σ_t·√h / 100), with σ_t the sample std of the last 60
    daily log returns ×100 (XGBoost's σ_t). Nothing is estimated."""

    name = "naive-vol60"
    window = 60

    def config(self) -> dict[str, Any]:
        return {
            "space": "log",
            "distribution": "normal",
            "window": self.window,
            "sigma": "sample std (n - 1) of the last `window` daily log returns",
        }

    def predict(self, history: pd.DataFrame, horizon: int) -> np.ndarray:
        close = history["close"].to_numpy(dtype=float)[-(self.window + 1) :]
        if len(close) <= self.window:
            raise ValueError(f"{self.name} needs {self.window + 1} sessions")
        sigma = np.std(np.diff(100 * np.log(close)), ddof=1)
        steps = np.arange(1, horizon + 1)[:, None]
        return close[-1] * np.exp(_Z * sigma * np.sqrt(steps) / 100)


class DriftForecaster(Forecaster):
    """Random walk plus the average historical log return per session."""

    name = "drift"

    def config(self) -> dict[str, Any]:
        return {"library": "statsforecast", "space": "log", "levels": list(LEVELS)}

    def predict(self, history: pd.DataFrame, horizon: int) -> np.ndarray:
        out = RandomWalkWithDrift().forecast(
            _log_close(history), h=horizon, level=list(LEVELS)
        )
        return _to_price_quantiles(out, horizon)


class ArimaForecaster(Forecaster):
    """AutoARIMA on log close, refit every 20 origins (V1 spec §3).

    Between refits, the fitted orders and coefficients are applied to the
    latest history with `forward()`, without re-estimating them.
    """

    name = "arima"
    refit_every = 20

    def __init__(self) -> None:
        self._model: AutoARIMA | None = None

    def config(self) -> dict[str, Any]:
        return {
            "library": "statsforecast",
            "space": "log",
            "levels": list(LEVELS),
            "season_length": 1,
            "refit_every": self.refit_every,
        }

    def fit(self, history: pd.DataFrame) -> None:
        self._model = AutoARIMA(season_length=1).fit(_log_close(history))

    def predict(self, history: pd.DataFrame, horizon: int) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("ArimaForecaster.predict called before fit")
        out = self._model.forward(_log_close(history), h=horizon, level=list(LEVELS))
        return _to_price_quantiles(out, horizon)
