"""Models built from other models' stored forecasts (`docs/COMBINATION_SPEC.md`).

Such a model declares its `sources`. Before its first origin, the runner
loads the stored forecasts of the sources for one stock (as
`report.load_forecasts` returns them) and passes them to `use_stored`. The
model then runs through the ordinary walk-forward: at each origin it gets
the history up to the origin, like every other model.

Leakage guard: the stored forecasts hold every origin, including origins
after the one being forecast. `StoredForecasts` hands them out only up to a
given origin, and the models here ask for nothing later. Realized prices
come only from the history the runner passes, never from the stored rows.
"""

import numpy as np
import pandas as pd

from fintech_larper.config import MAX_HORIZON
from fintech_larper.evaluation.metrics import QUANTILE_COLUMNS


class StoredForecasts:
    """One model's stored forecasts for one stock, as arrays indexed by
    origin: the quantiles (origin, horizon, level) in price and in log
    price, and the target dates (origin, horizon). Every origin must hold
    horizons 1 … `horizon`."""

    def __init__(self, fc: pd.DataFrame, model: str, horizon: int = MAX_HORIZON):
        rows = fc[fc["model"] == model] if "model" in fc else fc
        if rows.empty:
            raise ValueError(f"no stored {model} forecasts")
        if rows["ticker"].nunique() != 1:
            raise ValueError(f"stored {model} forecasts must be for one stock")
        rows = rows.sort_values(["origin_date", "horizon"])
        origins = pd.DatetimeIndex(rows["origin_date"].unique())
        expected = np.tile(np.arange(1, horizon + 1), len(origins))
        if len(rows) != len(expected) or (rows["horizon"].to_numpy() != expected).any():
            raise ValueError(
                f"stored {model} forecasts must hold horizons 1..{horizon} "
                "at every origin"
            )
        prices = rows[QUANTILE_COLUMNS].to_numpy(dtype=float)
        if not np.isfinite(prices).all() or (prices <= 0).any():
            raise ValueError(f"stored {model} quantiles must be positive prices")
        if (np.diff(prices, axis=1) < 0).any():
            raise ValueError(f"stored {model} quantiles must be sorted")
        n = len(origins)
        self.model = model
        self.ticker = str(rows["ticker"].iloc[0])
        self.origins = origins
        self.prices = prices.reshape(n, horizon, len(QUANTILE_COLUMNS))
        self.log_q = np.log(self.prices)
        self.targets = (
            pd.DatetimeIndex(rows["target_date"]).to_numpy().reshape(n, horizon)
        )

    def position(self, origin: pd.Timestamp) -> int:
        """Index of `origin`; raises if the model has no forecast there."""
        try:
            return int(self.origins.get_loc(origin))
        except KeyError:
            raise ValueError(
                f"no stored {self.model} forecast for {self.ticker} at origin "
                f"{pd.Timestamp(origin).date()}"
            ) from None

    def at(self, origin: pd.Timestamp) -> np.ndarray:
        """Log price quantiles (horizon, level) at `origin`."""
        return self.log_q[self.position(origin)]


def origin_of(history: pd.DataFrame) -> pd.Timestamp:
    """The forecast origin: the last session of the history."""
    if history.empty:
        raise ValueError("empty history")
    return pd.Timestamp(history.index[-1])
