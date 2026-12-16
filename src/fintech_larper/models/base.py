"""The interface every forecasting model implements."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd

from fintech_larper.config import QUANTILES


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
    # Bump when anything that changes the forecasts changes (code, checkpoint,
    # library version): stored forecasts are keyed by (name, version).
    version: ClassVar[str] = "1"
    # Refit every N origins; None = fit once at the first origin.
    refit_every: ClassVar[int | None] = None
    # Quantile levels `predict` returns. A model whose native levels differ
    # (e.g. TimesFM-3's deciles) declares them here. The runner then maps its
    # output to QUANTILES with the spec §4 rule and also stores the native
    # values.
    native_levels: ClassVar[tuple[float, ...]] = QUANTILES
    # "samples": `predict` returns sampled price paths instead of quantiles
    # (e.g. Kronos). The runner turns them into QUANTILES with one rule for
    # every such model (spec §4) and stores the paths as well.
    output: ClassVar[Literal["quantiles", "samples"]] = "quantiles"
    # True: one model is fit on every stock of the run together (e.g. a
    # fine-tuned foundation model). At each refit date the runner calls
    # `fit_pooled` instead of `fit`, with every stock's rows up to that date.
    pooled: ClassVar[bool] = False
    # Models built from other models' stored forecasts (COMBINATION_SPEC.md):
    # before the first origin of a stock, the runner loads the sources'
    # stored forecasts for that stock (same input version) and passes them
    # to `use_stored`. The run record names the source backtest runs.
    sources: ClassVar[tuple[type["Forecaster"], ...]] = ()

    def config(self) -> dict[str, Any]:
        """Hyperparameters and settings, recorded with every run."""
        return {}

    def fit(self, history: pd.DataFrame) -> None:
        """Train on `history`. Models without parameters can skip this."""

    def fit_pooled(self, histories: Mapping[str, pd.DataFrame]) -> None:
        """Train one model on `histories` ({ticker: rows up to the refit
        date}). Only for `pooled` models."""
        raise NotImplementedError(f"{self.name} is not a pooled model")

    def use_stored(self, forecasts: pd.DataFrame) -> None:
        """Receive one stock's stored forecasts of every model in `sources`
        (the layout of `report.load_forecasts`). Only for models with
        `sources`."""
        raise NotImplementedError(f"{self.name} reads no stored forecasts")

    def artifacts(self) -> list[Path]:
        """Files the fits produced (e.g. training logs), logged with the run."""
        return []

    def hardware(self) -> str | None:
        """Accelerator details for the run record (e.g. GPU, CUDA, torch).
        None for models that run on the CPU only."""
        return None

    @abstractmethod
    def predict(self, history: pd.DataFrame, horizon: int) -> np.ndarray:
        """Forecast close(t+1 ... t+horizon), in price units.

        Returns the quantiles, shape (horizon, len(native_levels)), or with
        `output = "samples"` the sampled paths, shape (n_paths, horizon)."""
