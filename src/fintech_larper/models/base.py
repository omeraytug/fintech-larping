"""The interface every forecasting model implements."""

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np
import pandas as pd


class Forecaster(ABC):
    """A per-stock forecaster.

    Lifecycle in the walk-forward (V1 spec §3):

    * `fit(history)` is called at each refit date with rows up to that date.
    * `predict(history, horizon)` is called at every origin with rows up to
      the origin. Between refits, parameters stay fixed; `history` is context.

    `history` is indexed by session_date and contains only the columns
    allowed by the input version (e.g. V1 = open, high, low, close).
    """

    name: ClassVar[str]
    version: ClassVar[str] = "1"
    # Refit every N origins; None = fit once at the first origin.
    refit_every: ClassVar[int | None] = None

    def config(self) -> dict[str, Any]:
        """Hyperparameters and settings, recorded with every run."""
        return {}

    def fit(self, history: pd.DataFrame) -> None:
        """Train on `history`. Models without parameters can skip this."""

    @abstractmethod
    def predict(self, history: pd.DataFrame, horizon: int) -> np.ndarray:
        """Return an array of shape (horizon, len(QUANTILES)): the forecast
        quantiles of close(t+1 ... t+horizon), in price units."""
