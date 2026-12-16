"""Volatility baselines with an explicit earnings jump
(docs/VOL_BASELINES_SPEC.md).

Each baseline splits a stock's variance into two parts:

* **normal variance**, estimated from non-earnings sessions only, with one
  estimator per baseline: close-to-close, Garman-Klass with the opening
  gap rescaled to the close-to-close level (60-session windows), HAR, or
  GJR-GARCH(1,1) with Student-t errors;
* **an earnings jump**: the session of the next release gets the mean
  squared close-to-close return of the stock's past earnings sessions in
  place of a normal session's variance.

The release is placed in `t+1 … t+h` with V3's estimated next earnings
session (`earn_next`) and the errors of the stock's past estimates, never
with announced dates. Every baseline's median is the last close, like
naive's, so only the distribution differs.

All returns are daily log returns ×100. Sessions are counted in rows of the
history, which are XNYS sessions.
"""

import hashlib
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

from fintech_larper.config import MAX_HORIZON, QUANTILES
from fintech_larper.models.base import Forecaster

log = logging.getLogger(__name__)

EARNINGS_COLUMNS = ("earn_since", "earn_next")
WINDOW = 60  # normal sessions behind the window estimators (naive-vol60's)
MIN_EVENTS = 8  # past earnings sessions (and estimate errors) a forecast needs
GK_C = 2 * math.log(2) - 1  # Garman-Klass coefficient of (ln C/O)²
HAR_LAGS = (1, 5, 22)  # Corsi (2009): daily, weekly and monthly components
GARCH_PATHS = 10_000

_TAU = np.asarray(QUANTILES)
_Z = ndtri(_TAU)
_UPPER = _TAU > 0.5  # levels solved numerically; the others follow by symmetry
_MEDIAN = list(QUANTILES).index(0.5)
# The mixture's quantiles are symmetric: τ and 1 − τ mirror each other.
assert np.allclose(_TAU, 1 - _TAU[::-1]) and _TAU[_MEDIAN] == 0.5
_BISECT_STEPS = 80


# --- Daily terms -----------------------------------------------------------


@dataclass(frozen=True)
class DailyTerms:
    """Per-session log terms ×100 of every row after the first (which has no
    previous close). `earn` marks earnings sessions (`earn_since == 0`)."""

    r: np.ndarray  # close-to-close, ln(C_i / C_{i-1})
    o: np.ndarray  # opening gap, ln(O_i / C_{i-1})
    u: np.ndarray  # ln(H_i / O_i)
    d: np.ndarray  # ln(L_i / O_i)
    c: np.ndarray  # ln(C_i / O_i)
    earn: np.ndarray

    def normal(self) -> "DailyTerms":
        """The non-earnings sessions only, in order."""
        keep = ~self.earn
        return DailyTerms(
            *(getattr(self, f)[keep] for f in ("r", "o", "u", "d", "c", "earn"))
        )

    def last(self, n: int) -> "DailyTerms":
        if len(self.r) < n:
            raise ValueError(f"needs {n} non-earnings sessions, has {len(self.r)}")
        return DailyTerms(
            *(getattr(self, f)[-n:] for f in ("r", "o", "u", "d", "c", "earn"))
        )


def require_earnings_columns(history: pd.DataFrame, name: str) -> None:
    missing = [c for c in EARNINGS_COLUMNS if c not in history.columns]
    if missing:
        raise ValueError(f"{name} needs the V3 input (missing {missing})")
    if history[list(EARNINGS_COLUMNS)].isna().any().any():
        raise ValueError(f"{name}: earnings timing has missing values")


def daily_terms(history: pd.DataFrame) -> DailyTerms:
    log = {
        k: 100 * np.log(history[k].to_numpy(dtype=float))
        for k in ("open", "high", "low", "close")
    }
    prev_close = log["close"][:-1]
    o_, h_, l_, c_ = (log[k][1:] for k in ("open", "high", "low", "close"))
    return DailyTerms(
        r=c_ - prev_close,
        o=o_ - prev_close,
        u=h_ - o_,
        d=l_ - o_,
        c=c_ - o_,
        earn=history["earn_since"].to_numpy()[1:] == 0,
    )


# --- Normal-variance estimators (variance of one session, in %²) -----------


def close_variance(t: DailyTerms) -> float:
    """Sample variance (n − 1) of the close-to-close returns: naive-vol60's
    σ_t², over whichever sessions `t` holds."""
    return float(np.var(t.r, ddof=1))


def gk_gap_terms(t: DailyTerms) -> np.ndarray:
    """Garman-Klass with the opening gap, one value per session (TTR's
    `gk.yz`): (ln O/C₋₁)² + ½(ln H/L)² − (2 ln 2 − 1)(ln C/O)². Never
    negative, since |ln C/O| ≤ ln H/L."""
    return t.o**2 + 0.5 * (t.u - t.d) ** 2 - GK_C * t.c**2


def gk_gap_variance(t: DailyTerms) -> float:
    """The mean of `gk_gap_terms` (1/n, as in TTR)."""
    return float(np.mean(gk_gap_terms(t)))


# --- Earnings jump and release timing ---------------------------------------


def earnings_moves(t: DailyTerms) -> np.ndarray:
    """Close-to-close returns of the past earnings sessions in the history."""
    return t.r[t.earn]


def jump_variance(t: DailyTerms) -> float:
    """The earnings session's variance: the mean squared close-to-close
    return of every past earnings session (no mean subtracted)."""
    moves = earnings_moves(t)
    if len(moves) < MIN_EVENTS:
        raise ValueError(f"needs {MIN_EVENTS} past earnings sessions, has {len(moves)}")
    return float(np.mean(moves**2))


def estimate_errors(earn_since: np.ndarray, earn_next: np.ndarray) -> np.ndarray:
    """For each pair of consecutive past earnings sessions a < b in the
    history: b − (a + earn_next[a]), the error of the next-release estimate
    made at a, in sessions (> 0: the release came later than estimated)."""
    events = np.flatnonzero(earn_since == 0)
    a, b = events[:-1], events[1:]
    return (b - (a + earn_next[a])).astype(int)


def release_probabilities(
    earn_since: np.ndarray,
    earn_next: np.ndarray,
    horizon: int,
    timing: Literal["errors", "estimate"] = "errors",
) -> np.ndarray:
    """P(the next release's session is t + k), k = 1 … horizon, at the last
    row t of the history (the rest of the mass lies beyond the horizon).

    * `"estimate"`: all mass on k* = max(earn_next[t], 1): an overdue
      release is expected at t + 1.
    * `"errors"`: the estimated position plus each past estimate error,
      keeping the positions after t (the release has not come yet); all mass
      on t + 1 if no past error reaches past t.
    """
    earn_since = np.asarray(earn_since)
    earn_next = np.asarray(earn_next)
    p = np.zeros(horizon)
    if timing == "estimate":
        k = max(int(earn_next[-1]), 1)
        if k <= horizon:
            p[k - 1] = 1.0
        return p
    if timing != "errors":
        raise ValueError(f"unknown release timing {timing!r}")
    errors = estimate_errors(earn_since, earn_next)
    if len(errors) < MIN_EVENTS:
        raise ValueError(f"needs {MIN_EVENTS} past estimate errors, has {len(errors)}")
    t = len(earn_since) - 1
    last = t - int(earn_since[-1])
    if last < 0:
        raise ValueError("the last earnings session is before the history starts")
    # Estimated position of the next release relative to t (≤ 0: overdue).
    offset = last + int(earn_next[last]) - t
    k = offset + errors
    k = k[k >= 1]
    if len(k) == 0:
        p[0] = 1.0
        return p
    counts = np.bincount(k, minlength=horizon + 1)[1 : horizon + 1]
    return counts / len(k)


# --- Predictive distribution -------------------------------------------------


def mixture_quantiles(
    normal: np.ndarray, jump: float, in_window: np.ndarray
) -> np.ndarray:
    """Quantiles (horizon × 9) of the h-session log return ×100.

    `normal[j]` is the normal variance of j sessions (j = 0 … horizon) and
    `in_window[h−1]` the probability that the release falls in t+1 … t+h.
    The return is a two-part zero-mean Gaussian mixture: with probability
    w_h variance normal[h−1] + jump (one session is the release), otherwise
    normal[h]. Its median is 0 and its quantiles are symmetric.
    """
    horizon = len(in_window)
    normal = np.asarray(normal, dtype=float)
    if normal.shape != (horizon + 1,):
        raise ValueError("normal needs one variance per j = 0 … horizon")
    s0 = np.sqrt(normal[1:])  # no release in the window
    s1 = np.sqrt(normal[:-1] + jump)  # release in the window
    w = np.clip(np.asarray(in_window, dtype=float), 0.0, 1.0)
    out = np.empty((horizon, len(_TAU)))
    for h in range(horizon):
        if w[h] == 0.0:
            out[h] = _Z * s0[h]
            continue
        if w[h] == 1.0:
            out[h] = _Z * s1[h]
            continue
        tau, z = _TAU[_UPPER], _Z[_UPPER]
        lo = z * min(s0[h], s1[h])
        hi = z * max(s0[h], s1[h])
        for _ in range(_BISECT_STEPS):
            mid = 0.5 * (lo + hi)
            cdf = w[h] * ndtr(mid / s1[h]) + (1 - w[h]) * ndtr(mid / s0[h])
            below = cdf < tau
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        upper = 0.5 * (lo + hi)
        out[h] = np.concatenate([-upper[::-1], [0.0], upper])
    return out


# --- The baselines -----------------------------------------------------------


class _EarningsVolBaseline(Forecaster):
    """Normal variance from one estimator plus the earnings jump; Gaussian
    mixture quantiles (spec §3)."""

    estimator: ClassVar[str]
    release_timing: ClassVar[Literal["errors", "estimate"]] = "errors"

    def config(self) -> dict[str, Any]:
        return {
            "space": "log",
            "estimator": self.estimator,
            "earnings_sessions": "excluded from the normal variance",
            "jump": "mean squared close-to-close return of all past earnings "
            "sessions, replacing one normal session's variance",
            "release_timing": self.release_timing,
            "distribution": "two-part Gaussian mixture",
            "min_events": MIN_EVENTS,
        }

    def normal_variances(self, terms: DailyTerms, horizon: int) -> np.ndarray:
        """normal[j]: the normal variance of j sessions, j = 0 … horizon."""
        raise NotImplementedError

    def release(self, history: pd.DataFrame, horizon: int) -> np.ndarray:
        return release_probabilities(
            history["earn_since"].to_numpy(),
            history["earn_next"].to_numpy(),
            horizon,
            self.release_timing,
        )

    def log_quantiles(self, history: pd.DataFrame, horizon: int) -> np.ndarray:
        require_earnings_columns(history, self.name)
        terms = daily_terms(history)
        normal = self.normal_variances(terms.normal(), horizon)
        p = self.release(history, horizon)
        return mixture_quantiles(normal, jump_variance(terms), np.cumsum(p))

    def predict(self, history: pd.DataFrame, horizon: int) -> np.ndarray:
        close = float(history["close"].iloc[-1])
        return close * np.exp(self.log_quantiles(history, horizon) / 100)


class _WindowBaseline(_EarningsVolBaseline):
    """One session's variance from the last WINDOW non-earnings sessions,
    flat over the horizon: normal[j] = j·σ²."""

    window: ClassVar[int] = WINDOW

    def session_variance(self, window: DailyTerms) -> float:
        raise NotImplementedError

    def config(self) -> dict[str, Any]:
        return super().config() | {"window": self.window}

    def normal_variances(self, terms: DailyTerms, horizon: int) -> np.ndarray:
        var = self.session_variance(terms.last(self.window))
        return var * np.arange(horizon + 1)


class CloseVolEarningsForecaster(_WindowBaseline):
    """naive-vol60's σ_t² over the last 60 non-earnings sessions, plus the
    earnings jump."""

    name = "cc60-earn"
    estimator = "close-to-close sample variance (n - 1)"

    def session_variance(self, window: DailyTerms) -> float:
        return close_variance(window)


def close_to_range_ratio(t: DailyTerms) -> float:
    """Mean r² over the mean Garman-Klass-with-gap term, over every normal
    session in `t`: rescales the range estimate to the close-to-close level
    (spec §6, D8)."""
    return float(np.mean(t.r**2) / np.mean(gk_gap_terms(t)))


class GarmanKlassEarningsForecaster(_WindowBaseline):
    """Garman-Klass with the opening gap over the last 60 non-earnings
    sessions, rescaled to the close-to-close level with the stock's whole
    normal history up to t, plus the earnings jump."""

    name = "gk60-earn"
    estimator = (
        "Garman-Klass with the opening gap (TTR gk.yz), mean (1/n), times mean r² "
        "/ mean GK term over all normal sessions up to t"
    )

    def session_variance(self, window: DailyTerms) -> float:
        return gk_gap_variance(window)

    def normal_variances(self, terms: DailyTerms, horizon: int) -> np.ndarray:
        return super().normal_variances(terms, horizon) * close_to_range_ratio(terms)


# --- HAR ---------------------------------------------------------------------


def har_regressors(v: np.ndarray) -> np.ndarray:
    """Rows (1, v_s, mean of the last 5 v, mean of the last 22 v) for every
    s with 22 values up to s (NaN before)."""
    n = len(v)
    out = np.full((n, 1 + len(HAR_LAGS)), np.nan)
    out[:, 0] = 1.0
    csum = np.concatenate([[0.0], np.cumsum(v)])
    for col, lag in enumerate(HAR_LAGS, start=1):
        s = np.arange(lag - 1, n)
        out[s, col] = (csum[s + 1] - csum[s + 1 - lag]) / lag
    out[: max(HAR_LAGS) - 1, 1:] = np.nan
    return out


def har_targets(r2: np.ndarray, j: int) -> np.ndarray:
    """y_s(j): the mean of r² over the next j sessions s+1 … s+j (NaN where
    they are not all in the data)."""
    n = len(r2)
    out = np.full(n, np.nan)
    csum = np.concatenate([[0.0], np.cumsum(r2)])
    s = np.arange(0, n - j)
    out[s] = (csum[s + 1 + j] - csum[s + 1]) / j
    return out


class HarEarningsForecaster(_EarningsVolBaseline):
    """Direct HAR per horizon on the non-earnings sessions, per stock, plus
    the earnings jump.

    Regressors: the Garman-Klass-with-gap term of the last session, and its
    means over the last 5 and 22 sessions. Target: the mean squared
    close-to-close return over the next j sessions. OLS with an intercept,
    one regression per j = 1 … 20, refit at every origin on all history
    (spec §6, D9).
    """

    name = "har-earn"
    estimator = (
        "direct HAR(1, 5, 22) by OLS; regressors Garman-Klass with gap, "
        "target squared close-to-close returns"
    )
    refit_every = 1

    def __init__(self) -> None:
        self._coef: np.ndarray | None = None  # (MAX_HORIZON, 4)
        self._fallback: np.ndarray | None = None  # training mean of y(j)

    def config(self) -> dict[str, Any]:
        return super().config() | {
            "lags": list(HAR_LAGS),
            "refit_every": self.refit_every,
            "pooled": False,
            "non_positive_forecast": "training mean of the target",
        }

    def fit(self, history: pd.DataFrame) -> None:
        require_earnings_columns(history, self.name)
        normal = daily_terms(history).normal()
        x = har_regressors(gk_gap_terms(normal))
        coef, fallback = [], []
        for j in range(1, MAX_HORIZON + 1):
            y = har_targets(normal.r**2, j)
            rows = ~np.isnan(x).any(axis=1) & ~np.isnan(y)
            if rows.sum() < 10 * x.shape[1]:
                raise ValueError(f"{self.name}: too few training rows ({rows.sum()})")
            beta, *_ = np.linalg.lstsq(x[rows], y[rows], rcond=None)
            coef.append(beta)
            fallback.append(y[rows].mean())
        self._coef = np.asarray(coef)
        self._fallback = np.asarray(fallback)

    def mean_variances(self, terms: DailyTerms) -> np.ndarray:
        """The forecast mean session variance over the next j normal
        sessions, j = 1 … MAX_HORIZON."""
        if self._coef is None or self._fallback is None:
            raise RuntimeError(f"{self.name}.predict called before fit")
        x = har_regressors(gk_gap_terms(terms))[-1]
        if np.isnan(x).any():
            raise ValueError(f"needs {max(HAR_LAGS)} non-earnings sessions")
        f = self._coef @ x
        return np.where(f > 0, f, self._fallback)

    def normal_variances(self, terms: DailyTerms, horizon: int) -> np.ndarray:
        if horizon > MAX_HORIZON:
            raise ValueError(f"fitted for horizons up to {MAX_HORIZON}")
        f = self.mean_variances(terms)[:horizon]
        return np.concatenate([[0.0], np.arange(1, horizon + 1) * f])


# --- GJR-GARCH(1,1) with Student-t errors -----------------------------------


@dataclass(frozen=True)
class GjrParams:
    omega: float
    alpha: float
    gamma: float
    beta: float
    nu: float

    @classmethod
    def from_arch(cls, params: pd.Series) -> "GjrParams":
        return cls(
            omega=float(params["omega"]),
            alpha=float(params["alpha[1]"]),
            gamma=float(params["gamma[1]"]),
            beta=float(params["beta[1]"]),
            nu=float(params["nu"]),
        )

    def as_array(self) -> np.ndarray:
        return np.array([self.omega, self.alpha, self.gamma, self.beta, self.nu])


def _gjr_model(returns: np.ndarray):
    from arch import arch_model

    return arch_model(
        returns, mean="zero", vol="GARCH", p=1, o=1, q=1, dist="t", rescale=False
    )


def gjr_next_variance(returns: np.ndarray, params: GjrParams) -> float:
    """σ²_{T+1} after filtering `returns` with fixed parameters."""
    fixed = _gjr_model(returns).fix(params.as_array())
    return float(fixed.forecast(horizon=1, reindex=False).variance.to_numpy()[-1, 0])


def simulate_gjr(
    params: GjrParams, next_variance: float, horizon: int, paths: int, rng
) -> np.ndarray:
    """Cumulative normal-session returns, shape (paths, horizon + 1), column
    j the sum of the first j sessions:
    ε_k = σ_k·z_k, z_k a Student-t(ν) draw scaled to unit variance,
    σ²_{k+1} = ω + (α + γ·1{ε_k < 0})·ε_k² + β·σ²_k."""
    nu = params.nu
    z = rng.standard_t(nu, size=(paths, horizon)) * math.sqrt((nu - 2) / nu)
    var = np.full(paths, next_variance)
    cum = np.zeros((paths, horizon + 1))
    for k in range(horizon):
        eps = np.sqrt(var) * z[:, k]
        cum[:, k + 1] = cum[:, k] + eps
        var = (
            params.omega
            + (params.alpha + params.gamma * (eps < 0)) * eps**2
            + params.beta * var
        )
    return cum


def history_seed(history: pd.DataFrame) -> int:
    """A seed derived from the history itself: the same inputs always give
    the same paths, also after a resumed run."""
    digest = hashlib.sha256()
    digest.update(history.index.asi8.tobytes())
    digest.update(np.ascontiguousarray(history.to_numpy(dtype=float)).tobytes())
    return int.from_bytes(digest.digest()[:8], "little") & (2**63 - 1)


def sample_quantiles(returns: np.ndarray) -> np.ndarray:
    """Empirical quantiles (numpy's linear rule) per horizon of sampled
    returns (paths × horizon), shifted so that the median is exactly 0."""
    q = np.quantile(returns, _TAU, axis=0).T
    return q - q[:, [_MEDIAN]]


class GjrGarchEarningsForecaster(_EarningsVolBaseline):
    """GJR-GARCH(1,1) with Student-t errors and zero mean, fit per stock on
    the non-earnings sessions' returns, plus the earnings jump. The
    predictive distribution is simulated (10,000 paths)."""

    name = "gjrt-earn"
    estimator = "GJR-GARCH(1,1), Student-t, zero mean (arch)"
    refit_every = 20
    paths: ClassVar[int] = GARCH_PATHS

    def __init__(self) -> None:
        self._params: GjrParams | None = None
        # Refits whose optimizer did not converge; the previous fit is kept.
        self.failed_fits: list[str] = []

    def config(self) -> dict[str, Any]:
        import arch

        return super().config() | {
            "library": f"arch {arch.__version__}",
            "refit_every": self.refit_every,
            "distribution": "simulated: GJR paths with Student-t draws, plus a "
            "Gaussian jump on the release session; median shifted to 0",
            "paths": self.paths,
            "seed": "sha256 of the history",
            "quantiles": "numpy linear",
            "non_convergence": "keep the previous fit and count it; stop if the "
            "first fit fails",
        }

    def fit(self, history: pd.DataFrame) -> None:
        require_earnings_columns(history, self.name)
        returns = daily_terms(history).normal().r
        res = _gjr_model(returns).fit(disp="off")
        if res.convergence_flag != 0:
            at = history.index[-1].date()
            if self._params is None:
                raise RuntimeError(
                    f"{self.name}: the first fit did not converge "
                    f"(flag {res.convergence_flag}) at {at}"
                )
            self.failed_fits.append(str(at))
            log.warning(
                "%s: the optimizer did not converge (flag %d) at %s; "
                "keeping the previous fit",
                self.name,
                res.convergence_flag,
                at,
            )
            return
        self._params = GjrParams.from_arch(res.params)

    def log_quantiles(self, history: pd.DataFrame, horizon: int) -> np.ndarray:
        if self._params is None:
            raise RuntimeError(f"{self.name}.predict called before fit")
        require_earnings_columns(history, self.name)
        terms = daily_terms(history)
        returns = terms.normal().r
        rng = np.random.default_rng(history_seed(history))
        cum = simulate_gjr(
            self._params,
            gjr_next_variance(returns, self._params),
            horizon,
            self.paths,
            rng,
        )
        p = self.release(history, horizon)
        # Release session per path: 1 … horizon, or horizon + 1 for none.
        probs = np.append(p, max(1.0 - p.sum(), 0.0))
        k = rng.choice(horizon + 1, size=self.paths, p=probs / probs.sum()) + 1
        jump = rng.normal(0.0, math.sqrt(jump_variance(terms)), size=self.paths)
        h = np.arange(1, horizon + 1)
        released = k[:, None] <= h[None, :]  # (paths, horizon)
        normal = np.take_along_axis(cum, h[None, :] - released, axis=1)
        return sample_quantiles(normal + released * jump[:, None])


VOL_BASELINES: Sequence[type[Forecaster]] = (
    CloseVolEarningsForecaster,
    GarmanKlassEarningsForecaster,
    HarEarningsForecaster,
    GjrGarchEarningsForecaster,
)
