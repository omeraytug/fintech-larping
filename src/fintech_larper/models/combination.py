"""Equal-weight quantile averaging of stored forecasts
(`docs/COMBINATION_SPEC.md` §3.1).

At each origin, stock and horizon, quantile level τ of the combination is
the mean of the members' τ-quantiles in log price: the geometric mean of
their prices. The members' quantiles are sorted, so their average is too.
The point forecast is the averaged median, as for every model. Nothing is
estimated: the members and the equal weights are fixed in the spec.

A combination is formed only where every member has a forecast. If one is
missing at an origin, the run stops; no row is formed from a subset of the
members.
"""

from typing import Any, ClassVar

import numpy as np
import pandas as pd

from fintech_larper.models.base import Forecaster
from fintech_larper.models.stored import StoredForecasts, origin_of
from fintech_larper.models.timesfm import TimesFM3Forecaster
from fintech_larper.models.vol_baselines import CloseVolEarningsForecaster
from fintech_larper.models.xgb import XGBoostForecaster


class QuantileAverage(Forecaster):
    """Equal-weight average of the members' quantiles in log price."""

    name: ClassVar[str]
    sources: ClassVar[tuple[type[Forecaster], ...]]

    def __init__(self) -> None:
        self._members: list[StoredForecasts] | None = None

    def config(self) -> dict[str, Any]:
        n = len(self.sources)
        return {
            "method": "equal-weight quantile averaging (COMBINATION_SPEC.md §3.1)",
            "space": "log price (geometric mean of the members' quantiles)",
            "members": {s.name: s.version for s in self.sources},
            "weights": [1 / n] * n,
            "missing_member": "not formed; the run stops",
        }

    def use_stored(self, forecasts: pd.DataFrame) -> None:
        self._members = [StoredForecasts(forecasts, s.name) for s in self.sources]

    def predict(self, history: pd.DataFrame, horizon: int) -> np.ndarray:
        if self._members is None:
            raise RuntimeError(f"{self.name}: call use_stored before predict")
        origin = origin_of(history)
        positions = [m.position(origin) for m in self._members]
        targets = [m.targets[i, :horizon] for m, i in zip(self._members, positions)]
        if any((t != targets[0]).any() for t in targets[1:]):
            raise ValueError(
                f"{self.name}: the members' target dates differ at origin "
                f"{origin.date()}"
            )
        log_q = np.mean(
            [m.log_q[i, :horizon] for m, i in zip(self._members, positions)], axis=0
        )
        return np.exp(log_q)


class Combo3(QuantileAverage):
    """XGBoost, TimesFM-3 and cc60-earn, equal weights (spec §3.1)."""

    name = "combo-3"
    sources = (XGBoostForecaster, TimesFM3Forecaster, CloseVolEarningsForecaster)
