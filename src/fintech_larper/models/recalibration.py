"""Online recalibration of stored quantiles (`docs/COMBINATION_SPEC.md` §3.2).

Adaptive conformal inference (ACI; Gibbs & Candès 2021, NeurIPS, eq. 2) with
one fixed step size, γ = 0.005, run separately for every stock, horizon,
chain of origins (below) and quantile level except the median. It is
implemented as the DtACI update (Gibbs & Candès 2024, JMLR 25(162),
Algorithm 2) with a single expert, which reduces to ACI exactly: the one
weight stays 1 and the reported level is the expert's.

**The family of sets.** For a level τ, the source model's quantile function
q̂_t(λ) is read off its 9 stored quantiles with the spec §4 rule (log price,
linear in the normal score Φ⁻¹(λ), outermost-segment extrapolation), so it
exists for every λ in (0, 1), with q̂_t(0) = 0 and q̂_t(1) = ∞ in price.
DtACI tracks a level λ_t and reports q̂_t(λ_t) as the τ-quantile. In the
papers' notation the set is {y ≤ q̂_t(1 − α_t)} with target miscoverage
α = 1 − τ, so λ = 1 − α.

**The update** (Gibbs & Candès 2021, eq. 2; 2024, §2.3). With
u_t = q̂_t⁻¹(y_t), the level at which the outcome is just covered (β_t in
the 2024 paper, here on the λ scale), each expert i moves its level by
λⁱ ← λⁱ + γᵢ(τ − 1{λⁱ ≥ u_t}), and its weight by exp(−η ℓ_τ(u_t − λⁱ)),
with ℓ_τ the pinball loss; then the weights are mixed with σ. The reported
level is the weighted mean of the experts' levels (Algorithm 2). The models
here use one expert, γ = 0.005, so this is λ ← λ + γ(τ − 1{λ ≥ u_t}).

**Delayed feedback: one sequence per chain of origins.** The outcome of
horizon h at an origin is the close h sessions later, so it is known only
h origins on. For each horizon h, the origins are split into h interleaved
chains (origin positions with the same remainder mod h). In a chain,
consecutive origins are h sessions apart: each outcome is known exactly at
the chain's next origin, as the papers assume, and the outcomes' windows do
not overlap. Each chain runs its own DtACI. This is the subsampling
reduction for delayed feedback (Weinberger & Ordentlich 2002, IEEE Trans.
Inf. Theory 48(7)); at h = 1 there is one chain and no delay. The update
used by Wang & Hyndman (2024, arXiv:2410.13115, eq. 2), one sequence per
horizon updated h steps late, was rejected on synthetic data (spec §3.2).

**Fixed a priori** (no value is chosen on the backtest): γ = 0.005, the 2021
paper's value; the level starts at the nominal level. The choice of ACI over
DtACI's grid of step sizes was made on synthetic data only (spec §3.2). The
median is not adjusted, so the point forecast stays the source's.
"""

import math
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

from fintech_larper.config import MEDIAN_INDEX, QUANTILES
from fintech_larper.models.base import Forecaster
from fintech_larper.models.combination import Combo3
from fintech_larper.models.quantiles import MAPPING_RULE
from fintech_larper.models.stored import StoredForecasts, origin_of
from fintech_larper.models.timesfm import TimesFM3Forecaster
from fintech_larper.models.vol_baselines import CloseVolEarningsForecaster
from fintech_larper.models.xgb import XGBoostForecaster

# Gibbs & Candès (2021), §2.1: the step size of the models here (plain ACI).
ACI_GAMMA = 0.005
# Gibbs & Candès (2024), §4: the candidate step sizes of every experiment, the
# default of `DtACI` (used by the synthetic check, not by the models here).
GAMMAS = (0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128)
# §3.1: σ and η are set for intervals of |I| = 500 steps, σ = 1 / (2|I|).
INTERVAL = 500
SIGMA = 1 / (2 * INTERVAL)
# Levels that are adjusted: all but the median.
ADJUSTED = tuple(q for q in QUANTILES if q != 0.5)
N_LOWER = sum(q < 0.5 for q in ADJUSTED)
# Reported levels stay inside (0, 1): q̂(0) and q̂(1) are not finite prices.
LEVEL_BOUNDS = (0.001, 0.999)

_Z = ndtri(np.asarray(QUANTILES))  # normal scores of the 9 levels


def dtaci_eta(tau: float, k: int = len(GAMMAS), interval: int = INTERVAL) -> float:
    """Gibbs & Candès (2024), §3.1: η = √(3/|I|) · √((log(k|I|) + 2) /
    ((1 − α)²α²)), their fixed choice for a target miscoverage α. It is
    symmetric in α and 1 − α, so τ can be passed as α."""
    return math.sqrt(3 / interval) * math.sqrt(
        (math.log(k * interval) + 2) / ((1 - tau) ** 2 * tau**2)
    )


# --- The source model's quantile function (spec §4 rule) ------------------------


def quantile_at(log_q: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Log price quantiles at arbitrary `levels` in (0, 1) from the 9 sorted
    log quantiles `log_q` (..., 9): linear in Φ⁻¹(λ) between the 9 levels,
    and beyond them the outermost segment extended (V1 spec §4).

    `levels` has shape (..., m) with the leading shape of `log_q`. A level
    equal to one of the 9 returns that stored quantile exactly."""
    log_q = np.asarray(log_q, dtype=float)
    z = ndtri(np.asarray(levels, dtype=float))
    j = np.clip(np.searchsorted(_Z, z) - 1, 0, len(_Z) - 2)
    w = (z - _Z[j]) / (_Z[j + 1] - _Z[j])
    lo = np.take_along_axis(log_q, j, axis=-1)
    hi = np.take_along_axis(log_q, j + 1, axis=-1)
    return lo * (1 - w) + hi * w


def pit(log_q: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The smallest level λ with `quantile_at(log_q, λ) >= y`: the inverse of
    the quantile function, i.e. the outcome's PIT value under it. 0 or 1
    where a flat outermost segment never reaches `y`.

    `log_q` (..., 9) sorted; `y` (...) in log price."""
    log_q = np.asarray(log_q, dtype=float)
    y = np.asarray(y, dtype=float)
    below = (log_q < y[..., None]).sum(axis=-1)
    j = np.clip(below - 1, 0, len(_Z) - 2)
    lo = np.take_along_axis(log_q, j[..., None], axis=-1)[..., 0]
    hi = np.take_along_axis(log_q, (j + 1)[..., None], axis=-1)[..., 0]
    rise = hi - lo
    with np.errstate(divide="ignore", invalid="ignore"):
        z = _Z[j] + (y - lo) / rise * (_Z[j + 1] - _Z[j])
    # A flat segment only happens beyond the outermost levels here.
    z = np.where(rise > 0, z, np.where(below == 0, -np.inf, np.inf))
    return ndtr(z)


# --- DtACI ---------------------------------------------------------------------


def covered(level: np.ndarray, u: np.ndarray | float) -> np.ndarray:
    """Whether the set at `level` holds the outcome (1 − err in the papers):
    always at level ≥ 1, never at level ≤ 0 (Gibbs & Candès 2021, §2)."""
    level = np.asarray(level, dtype=float)
    return (level >= 1) | ((level > 0) & (level >= u))


def pinball(tau: np.ndarray, u: np.ndarray | float, level: np.ndarray) -> np.ndarray:
    """ℓ_τ(u − λ): the 2024 paper's loss ℓ(β, θ) on the λ scale."""
    d = np.asarray(u, dtype=float) - level
    return np.maximum(tau * d, (tau - 1) * d)


class DtACI:
    """Algorithm 2 of Gibbs & Candès (2024) for many sequences at once: one
    per index of `shape` (e.g. horizons) and per level of `taus`, each with
    the experts of `gammas`. Feedback for a sequence may arrive late: the
    caller passes the expert levels that were issued with the forecast."""

    def __init__(
        self,
        taus: tuple[float, ...],
        shape: tuple[int, ...] = (),
        gammas: tuple[float, ...] = GAMMAS,
        sigma: float = SIGMA,
        etas: tuple[float, ...] | None = None,
    ) -> None:
        self.taus = np.asarray(taus, dtype=float)[:, None]  # (L, 1)
        self.gammas = np.asarray(gammas, dtype=float)  # (K,)
        self.sigma = sigma
        etas = etas if etas is not None else [dtaci_eta(t, len(gammas)) for t in taus]
        self.etas = np.asarray(etas, dtype=float)[:, None]
        full = (*shape, len(taus), len(gammas))
        self.levels = np.broadcast_to(self.taus, full).copy()  # experts' λ
        self.weights = np.full(full, 1 / len(gammas))  # probabilities p

    def level(self, index=()) -> np.ndarray:
        """The reported levels ᾱ = Σᵢ pⁱλⁱ of the sequences at `index` (all
        by default), shape (..., L)."""
        return (self.weights[index] * self.levels[index]).sum(axis=-1)

    def update(self, index, issued: np.ndarray, u: float) -> None:
        """Apply one outcome with PIT value `u` to the sequences at `index`
        (of `shape`); `issued` (L, K) are the expert levels that were used
        for that forecast."""
        k = len(self.gammas)
        loss = pinball(self.taus, u, issued)
        w = self.weights[index] * np.exp(-self.etas * loss)
        self.weights[index] = (1 - self.sigma) * w / w.sum(-1, keepdims=True) + (
            self.sigma / k
        )
        self.levels[index] += self.gammas * (self.taus - covered(issued, u))


def reported_levels(levels: np.ndarray) -> np.ndarray:
    """The 9 levels to read off the quantile function, from the adjusted
    levels (..., 8): lower levels kept in [0.001, 0.5], upper levels in
    [0.5, 0.999], the median at 0.5. Levels may still cross on one side;
    the runner sorts the quantiles and counts the crossings (spec §4)."""
    low, high = LEVEL_BOUNDS
    lower = np.clip(levels[..., :N_LOWER], low, 0.5)
    upper = np.clip(levels[..., N_LOWER:], 0.5, high)
    median = np.full(levels.shape[:-1] + (1,), 0.5)
    return np.concatenate([lower, median, upper], axis=-1)


class OnlineRecalibration(Forecaster):
    """ACI (γ = 0.005) on one source model's stored quantiles (spec §3.2)."""

    name: ClassVar[str]
    source: ClassVar[type[Forecaster]]

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        if "source" in cls.__dict__:
            cls.sources = (cls.source,)

    def __init__(self) -> None:
        self._src: StoredForecasts | None = None

    def config(self) -> dict[str, Any]:
        return {
            "method": "ACI (Gibbs & Candes 2021, eq. 2), one step size, one per "
            "stock, horizon, chain and quantile level (COMBINATION_SPEC.md §3.2); "
            "the DtACI update with a single expert",
            "source": {self.source.name: self.source.version},
            "levels_adjusted": list(ADJUSTED),
            "median": "not adjusted: the source's",
            "gamma": ACI_GAMMA,
            "start": "the nominal level",
            "feedback": "horizon h: h interleaved chains of origins h sessions "
            "apart, one DtACI each; an outcome is applied at its chain's next "
            "origin, whose session is its target date",
            "quantile_function": MAPPING_RULE,
            "level_bounds": list(LEVEL_BOUNDS),
            "monotone": "lower levels <= 0.5 <= upper levels; crossings on one "
            "side are sorted and counted by the runner",
        }

    def use_stored(self, forecasts: pd.DataFrame) -> None:
        self._src = StoredForecasts(forecasts, self.source.name)
        n, horizons, _ = self._src.log_q.shape
        # One DtACI per horizon and chain: horizon h uses chains 0 … h − 1.
        self._dtaci = DtACI(ADJUSTED, shape=(horizons, horizons), gammas=(ACI_GAMMA,))
        self._levels = np.empty((n, horizons, len(ADJUSTED)))  # reported
        self._next = 0  # first origin position not yet issued

    def predict(self, history: pd.DataFrame, horizon: int) -> np.ndarray:
        if self._src is None:
            raise RuntimeError(f"{self.name}: call use_stored before predict")
        origin = origin_of(history)
        i = self._src.position(origin)
        if i + 1 < self._next:
            raise ValueError(f"{self.name}: origins must be forecast in order")
        self._advance(i, np.log(history["close"]))
        log_q = self._src.log_q[i, :horizon]
        levels = reported_levels(self._levels[i, :horizon])
        out = np.exp(quantile_at(log_q, levels))
        out[:, MEDIAN_INDEX] = self._src.prices[i, :horizon, MEDIAN_INDEX]
        return out

    def _advance(self, i: int, log_close: pd.Series) -> None:
        """Issue every stored origin up to position `i`, in order. Before
        origin s, each horizon h's chain applies the outcome of its previous
        origin s − h, whose target must be on or before origin s. Origins the
        runner skips (a resumed run) are issued all the same, so the levels
        depend only on the stored forecasts and on closes up to each
        origin."""
        src = self._src
        while self._next <= i:
            s = self._next
            now = src.origins[s]
            for hi in range(src.targets.shape[1]):
                h = hi + 1
                chain = (hi, s % h)
                p = s - h
                if p >= 0:
                    target = pd.Timestamp(src.targets[p, hi])
                    if target > now or target not in log_close.index:
                        raise ValueError(
                            f"{self.name}: the h{h} outcome of origin "
                            f"{src.origins[p].date()} (target {target.date()}) "
                            f"is not a known close at origin {now.date()}"
                        )
                    u = pit(src.log_q[p, hi], log_close.loc[target])
                    self._dtaci.update(chain, self._dtaci.levels[chain].copy(), u)
                self._levels[s, hi] = self._dtaci.level(chain)
            self._next += 1


class XGBoostACI(OnlineRecalibration):
    name = "xgboost-aci"
    source = XGBoostForecaster


class CloseVolEarningsACI(OnlineRecalibration):
    name = "cc60-earn-aci"
    source = CloseVolEarningsForecaster


class TimesFM3ACI(OnlineRecalibration):
    name = "timesfm3-aci"
    source = TimesFM3Forecaster


class Combo3ACI(OnlineRecalibration):
    name = "combo-3-aci"
    source = Combo3
