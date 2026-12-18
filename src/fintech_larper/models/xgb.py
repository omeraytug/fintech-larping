"""XGBoost quantile regression (V1 spec §3, "XGBoost").

At each refit date (every 20 origins) one model is trained from scratch on
the five stocks together (a `pooled` model). It is direct and multi-output:

* one booster per horizon h = 1 … 20, each emitting the 9 quantiles with
  XGBoost's multi-quantile objective (`reg:quantileerror`);
* the target is the h-session log return scaled by the origin's recent
  volatility, `y = 100·ln(P(t+h)/P(t)) / (σ_t·√h)`, where σ_t is the sample
  std of the last 60 daily log returns ×100. Every stock and horizon then has
  a target of roughly unit scale, and a quantile `q` maps back to the price
  `P(t)·exp(q·σ_t·√h / 100)`;
* features are computed from the OHLC history up to the origin and are
  scale-free (returns and ratios, never a price level: spec §7).

Every feature of an origin uses only the last `LOOKBACK` sessions, with
window statistics computed per window, so a forecast from a 61-session tail
sees bit for bit the features training saw for the same session.

The tree settings come from a pre-registered inner validation on data up to
2021-12-31 (`inner_validation`); until they are recorded below, the model
refuses to fit. Fitted boosters are cached under `data/models/`
(`models.cache`), so the other stocks of a run and a resumed run load them.
"""

import functools
import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from statistics import NormalDist
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from fintech_larper.config import MAX_HORIZON, QUANTILES, SYMBOLS, TRAIN_END
from fintech_larper.evaluation.metrics import crps_from_quantiles
from fintech_larper.models.base import Forecaster
from fintech_larper.models.cache import (
    check_cached,
    data_hash,
    file_sha256,
    spec_hash,
    write_json,
)

log = logging.getLogger(__name__)

REFIT_EVERY = 20  # origins between refits (spec §3)

# --- Features (spec §3, fixed before any training) ---------------------------

SCALE_WINDOW = 60  # daily returns behind σ_t
RETURN_LAGS = (1, 2, 5, 10, 20, 60)
VOL_WINDOWS = (5, 20)
RANGE_WINDOWS = (1, 5, 20)
Z_WINDOWS = (20, 40)
EXTREME_WINDOW = 60
# Sessions a forecast needs: 60 returns take 61 closes.
LOOKBACK = SCALE_WINDOW + 1

FEATURES: tuple[str, ...] = (
    *(f"ret{k}" for k in RETURN_LAGS),
    *(f"vol{k}" for k in VOL_WINDOWS),
    "scale",
    *(f"range{k}" for k in RANGE_WINDOWS),
    "gap",
    "intraday",
    "close_location",
    *(f"z{k}" for k in Z_WINDOWS),
    f"high{EXTREME_WINDOW}",
    f"low{EXTREME_WINDOW}",
)

# V2 (V2 spec §3): added when the input has volume. Each is the log ratio of
# the mean volume over the last k sessions to the mean over VOLUME_BASE.
VOLUME_WINDOWS = (1, 5, 20)
VOLUME_BASE = 60
VOLUME_FEATURES: tuple[str, ...] = tuple(f"volume{k}" for k in VOLUME_WINDOWS)

# V3 (V3 spec §3): added when the input has the market closes. S is the
# S&P 500 close, X the VIX close; returns are scaled by σ^S_t, the market's
# own σ_t.
MARKET_RETURN_LAGS = (1, 5, 20)
MARKET_VOL_WINDOW = 20
CORR_WINDOW = 60
VIX_CHANGE_LAG = 5
TRADING_DAYS = 252  # annualizes a daily σ for the comparison with VIX
MARKET_FEATURES: tuple[str, ...] = (
    *(f"mkt_ret{k}" for k in MARKET_RETURN_LAGS),
    f"mkt_vol{MARKET_VOL_WINDOW}",
    f"corr{CORR_WINDOW}",
    "vix_stock",
    "vix_market",
    f"vix_change{VIX_CHANGE_LAG}",
)
# V3: the earnings timing, precomputed in the input (data.inputs) because
# its estimate looks a year back, beyond LOOKBACK.
EARNINGS_FEATURES: tuple[str, ...] = ("earn_since", "earn_next")

# Feature groups, in feature order (the V3 gain diagnostic, spec §4).
FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "ohlc": FEATURES,
    "volume": VOLUME_FEATURES,
    "market": MARKET_FEATURES,
    "earnings": EARNINGS_FEATURES,
}


def feature_names(columns: Sequence[str]) -> tuple[str, ...]:
    """The features of an input: V1's, plus the volume features if the input
    has volume, the market features if it has the market closes, and the
    earnings features if it has the earnings timing."""
    names = FEATURES
    if "volume" in columns:
        names += VOLUME_FEATURES
    if "market_close" in columns:
        names += MARKET_FEATURES
    if "earn_since" in columns:
        names += EARNINGS_FEATURES
    return names


# --- Training and the inner validation (spec §3) -----------------------------

LEARNING_RATE = 0.05
SUBSAMPLE = 0.8
COLSAMPLE = 0.8
THREADS = 8  # results do not depend on it; recorded with the run
SEED = 0
SEED_REPEATS = (1, 2)
INNER_TRAIN_END = date(2020, 6, 30)
INNER_VALID_START = date(2020, 7, 1)
GRID_DEPTHS = (2, 3, 4, 6)
GRID_MIN_CHILD_WEIGHTS = (10, 100)
GRID_ROUNDS = (50, 100, 200, 400, 800)
TIE_DECIMALS = 4

# The inner validation's choice, recorded in the spec changelog (2026-12-07,
# "M10 XGBoost inner validation") before any refit was trained. If None, the
# model refuses to fit.
MAX_DEPTH: int | None = 2
MIN_CHILD_WEIGHT: float | None = 100
ROUNDS: int | None = 100

MODELS_DIR = Path("data/models")  # gitignored, like all of data/
RECORD = "training.json"  # written last: its presence marks a finished fit
BOOSTER_FILES = tuple(f"h{h:02d}.ubj" for h in range(1, MAX_HORIZON + 1))


@dataclass(frozen=True)
class TreeSettings:
    """Everything that shapes a fit apart from the data."""

    max_depth: int
    min_child_weight: float
    rounds: int
    learning_rate: float = LEARNING_RATE
    subsample: float = SUBSAMPLE
    colsample_bytree: float = COLSAMPLE
    seed: int = SEED

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def params(self) -> dict[str, Any]:
        """XGBoost's training parameters."""
        return {
            "objective": "reg:quantileerror",
            "quantile_alpha": np.array(QUANTILES),
            "tree_method": "hist",
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "min_child_weight": self.min_child_weight,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "seed": self.seed,
            "nthread": THREADS,
        }


def selected_settings() -> TreeSettings | None:
    """The configuration the inner validation chose, once recorded."""
    if MAX_DEPTH is None or MIN_CHILD_WEIGHT is None or ROUNDS is None:
        return None
    return TreeSettings(MAX_DEPTH, MIN_CHILD_WEIGHT, ROUNDS)


# --- Features and targets -------------------------------------------------------


def _per_window(x: np.ndarray, k: int, fn: Callable) -> np.ndarray:
    """`fn` over each window of the last k values; NaN before the first full
    window (or wherever a window holds a NaN)."""
    out = np.full(len(x), np.nan)
    if len(x) >= k:
        out[k - 1 :] = fn(sliding_window_view(x, k), axis=-1)
    return out


_std = functools.partial(np.std, ddof=1)


def _per_window_corr(a: np.ndarray, b: np.ndarray, k: int) -> np.ndarray:
    """The correlation of a and b over each window of the last k values;
    NaN before the first full window."""
    out = np.full(len(a), np.nan)
    if len(a) >= k:
        wa, wb = sliding_window_view(a, k), sliding_window_view(b, k)
        da = wa - wa.mean(axis=-1, keepdims=True)
        db = wb - wb.mean(axis=-1, keepdims=True)
        out[k - 1 :] = (da * db).sum(axis=-1) / np.sqrt(
            (da * da).sum(axis=-1) * (db * db).sum(axis=-1)
        )
    return out


def _positive(frame: pd.DataFrame, column: str) -> np.ndarray:
    values = frame[column].to_numpy(dtype=float)
    if not (np.isfinite(values) & (values > 0)).all():
        raise ValueError(f"{column} must be positive and finite")
    return values


def _lag(x: np.ndarray, k: int) -> np.ndarray:
    """x[t] − x[t−k], NaN for the first k rows."""
    out = np.full(len(x), np.nan)
    out[k:] = x[k:] - x[:-k]
    return out


def scale(frame: pd.DataFrame) -> np.ndarray:
    """σ_t: the sample std of the last SCALE_WINDOW daily log returns ×100."""
    returns = _lag(100 * np.log(frame["close"].to_numpy(dtype=float)), 1)
    return _per_window(returns, SCALE_WINDOW, _std)


def feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """The features of every session of one stock (NaN until LOOKBACK
    sessions exist). Scale-free: log returns and ranges are divided by σ_t
    (and √k for a k-session return), z-scores and positions are ratios."""
    o, h, low, c = (
        frame[col].to_numpy(dtype=float) for col in ("open", "high", "low", "close")
    )
    log_c = 100 * np.log(c)
    returns = _lag(log_c, 1)
    s = _per_window(returns, SCALE_WINDOW, _std)
    out: dict[str, np.ndarray] = {}
    for k in RETURN_LAGS:
        out[f"ret{k}"] = _lag(log_c, k) / (s * np.sqrt(k))
    for k in VOL_WINDOWS:
        out[f"vol{k}"] = _per_window(returns, k, _std) / s
    out["scale"] = s
    day_range = 100 * np.log(h / low)
    for k in RANGE_WINDOWS:
        out[f"range{k}"] = _per_window(day_range, k, np.mean) / s
    previous = np.concatenate([[np.nan], log_c[:-1]])
    out["gap"] = (100 * np.log(o) - previous) / s
    out["intraday"] = (log_c - 100 * np.log(o)) / s
    spread = h - low
    out["close_location"] = np.divide(
        c - low, spread, out=np.full(len(c), 0.5), where=spread > 0
    )
    for k in Z_WINDOWS:
        out[f"z{k}"] = (c - _per_window(c, k, np.mean)) / _per_window(c, k, _std)
    top = _per_window(h, EXTREME_WINDOW, np.max)
    bottom = _per_window(low, EXTREME_WINDOW, np.min)
    out[f"high{EXTREME_WINDOW}"] = (100 * np.log(top) - log_c) / s
    out[f"low{EXTREME_WINDOW}"] = (log_c - 100 * np.log(bottom)) / s
    if "volume" in frame.columns:
        v = _positive(frame, "volume")
        base = _per_window(v, VOLUME_BASE, np.mean)
        for k in VOLUME_WINDOWS:
            out[f"volume{k}"] = np.log(_per_window(v, k, np.mean) / base)
    if "market_close" in frame.columns:
        log_m = 100 * np.log(_positive(frame, "market_close"))
        m_returns = _lag(log_m, 1)
        m_s = _per_window(m_returns, SCALE_WINDOW, _std)
        for k in MARKET_RETURN_LAGS:
            out[f"mkt_ret{k}"] = _lag(log_m, k) / (m_s * np.sqrt(k))
        out[f"mkt_vol{MARKET_VOL_WINDOW}"] = (
            _per_window(m_returns, MARKET_VOL_WINDOW, _std) / m_s
        )
        out[f"corr{CORR_WINDOW}"] = _per_window_corr(returns, m_returns, CORR_WINDOW)
        vix = _positive(frame, "vix_close")
        # VIX is an annualized volatility in percent; σ_t is a daily one in
        # percent, so σ_t·√252 puts both on the same footing.
        out["vix_stock"] = np.log(vix / (s * np.sqrt(TRADING_DAYS)))
        out["vix_market"] = np.log(vix / (m_s * np.sqrt(TRADING_DAYS)))
        out[f"vix_change{VIX_CHANGE_LAG}"] = _lag(np.log(vix), VIX_CHANGE_LAG)
    if "earn_since" in frame.columns:
        for name in EARNINGS_FEATURES:
            values = frame[name].to_numpy(dtype=float)
            if not (np.isfinite(values) & (values >= 0)).all():
                raise ValueError(f"{name} must be finite and non-negative")
            out[name] = values
    table = pd.DataFrame(out, index=frame.index)
    assert tuple(table.columns) == feature_names(frame.columns)
    return table


def examples(frame: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """One row per session with complete features: the features, the scaled
    target `y` (NaN where t+h is past the frame), and `first` / `last`, the
    sessions t+1 and t+MAX_HORIZON (NaT past the frame)."""
    if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
        raise ValueError("frame index must be sorted, unique sessions")
    table = feature_frame(frame)
    log_c = 100 * np.log(frame["close"].to_numpy(dtype=float))
    move = np.full(len(frame), np.nan)
    move[:-horizon] = log_c[horizon:] - log_c[:-horizon]
    table["y"] = move / (table["scale"].to_numpy() * np.sqrt(horizon))
    dates = pd.DatetimeIndex(frame.index)
    table["first"] = pd.Series(dates, index=dates).shift(-1).to_numpy()
    table["last"] = pd.Series(dates, index=dates).shift(-MAX_HORIZON).to_numpy()
    return table[table[list(feature_names(frame.columns))].notna().all(axis=1)]


@dataclass(frozen=True)
class Rows:
    """Pooled examples for one horizon: features, scaled targets, and the
    ticker and origin of each row."""

    x: np.ndarray
    y: np.ndarray
    ticker: np.ndarray
    origin: pd.DatetimeIndex
    features: tuple[str, ...] = FEATURES
    # Rows with a known target left out by a model's own row rule, per stock
    # (None: the model has no such rule).
    dropped: Mapping[str, int] | None = None
    # Rows kept under each part of a model's row rule, per part and stock
    # (None: the rule has one part).
    parts: Mapping[str, Mapping[str, int]] | None = None

    def __len__(self) -> int:
        return len(self.y)

    def counts(self) -> dict[str, int]:
        names, counts = np.unique(self.ticker, return_counts=True)
        return {str(n): int(c) for n, c in zip(names, counts, strict=True)}


def _shared_features(histories: Mapping[str, pd.DataFrame]) -> tuple[str, ...]:
    """The feature names of the pooled input; every stock must have the same
    input columns."""
    names = {feature_names(frame.columns) for frame in histories.values()}
    if len(names) != 1:
        raise ValueError("pooled histories must all have the same input columns")
    return names.pop()


def pooled_rows(
    histories: Mapping[str, pd.DataFrame],
    horizon: int,
    keep: Callable[[pd.DataFrame], pd.Series] | None = None,
) -> Rows:
    """Every stock's examples with a known target, in ticker order; `keep`
    filters them further."""
    names = _shared_features(histories)
    xs, ys, tickers, origins = [], [], [], []
    for ticker in sorted(histories):
        table = examples(histories[ticker], horizon)
        table = table[table["y"].notna()]
        if keep is not None:
            table = table[keep(table)]
        xs.append(table[list(names)].to_numpy())
        ys.append(table["y"].to_numpy())
        tickers.append(np.full(len(table), ticker))
        origins.append(table.index)
    rows = Rows(
        x=np.concatenate(xs),
        y=np.concatenate(ys),
        ticker=np.concatenate(tickers),
        origin=pd.DatetimeIndex(np.concatenate(origins)),
        features=names,
    )
    if not len(rows):
        raise ValueError(f"no complete example for horizon {horizon}")
    return rows


# --- Training ---------------------------------------------------------------------


def train_booster(rows: Rows, settings: TreeSettings, rounds: int | None = None):
    import xgboost as xgb

    data = xgb.DMatrix(
        rows.x, rows.y, nthread=THREADS, feature_names=list(rows.features)
    )
    return xgb.train(settings.params(), data, num_boost_round=rounds or settings.rounds)


def crps(q: np.ndarray, y: np.ndarray) -> float:
    """The spec §5.2 quantile CRPS averaged over rows (here in scaled-target
    units): the scorer's own formula."""
    return float(crps_from_quantiles(y, q).mean())


def xgboost_version() -> str:
    import xgboost as xgb

    return xgb.__version__


# --- The model -------------------------------------------------------------------


@dataclass
class _Fit:
    directory: Path
    trained: bool = False


class XGBoostForecaster(Forecaster):
    """XGBoost multi-quantile regression, pooled over the five stocks and
    refit from scratch every 20 origins (V1 spec §3)."""

    name = "xgboost"
    version = "1"
    refit_every = REFIT_EVERY
    pooled = True
    feature_groups: ClassVar[Mapping[str, tuple[str, ...]]] = FEATURE_GROUPS

    def __init__(
        self,
        settings: TreeSettings | None = None,
        models_dir: Path = MODELS_DIR,
        tickers: Sequence[str] = SYMBOLS,
    ) -> None:
        self._settings = settings
        self._models_dir = models_dir
        self._tickers = tuple(sorted(tickers))
        self._boosters: list = []
        self._fits: list[_Fit] = []

    @property
    def settings(self) -> TreeSettings | None:
        return self._settings or selected_settings()

    def config(self) -> dict[str, Any]:
        s = self.settings
        return {
            "library": f"xgboost {xgboost_version()}",
            "objective": "reg:quantileerror (all 9 levels in one booster)",
            "strategy": f"direct: one booster per horizon 1..{MAX_HORIZON}",
            "pooled": list(self._tickers),
            "target": "100*ln(P[t+h]/P[t]) / (sigma_t * sqrt(h))",
            "scale": f"sigma_t = sample std of the last {SCALE_WINDOW} daily "
            "log returns x100",
            "features": list(FEATURES),
            "volume_features": f"{list(VOLUME_FEATURES)}, when the input has "
            f"volume (V2): ln(mean volume over k sessions / over {VOLUME_BASE})",
            "market_features": f"{list(MARKET_FEATURES)}, when the input has the "
            "S&P 500 and VIX closes (V3 spec §3)",
            "earnings_features": f"{list(EARNINGS_FEATURES)}, when the input has "
            "the earnings timing (V3 spec §2)",
            "lookback": LOOKBACK,
            "training_rows": "every session with complete features and "
            "t+h <= refit date",
            "settings": s.as_dict() if s else None,
            "threads": THREADS,
            "refit_every": self.refit_every,
        }

    def fit(self, history: pd.DataFrame) -> None:
        raise TypeError(f"{self.name} is pooled: the runner calls fit_pooled")

    def features(self, histories: Mapping[str, pd.DataFrame]) -> tuple[str, ...]:
        """The features of a fit on `histories`, in booster order."""
        return _shared_features(histories)

    def row_source(
        self, histories: Mapping[str, pd.DataFrame]
    ) -> Callable[[int], Rows]:
        """The training rows of each horizon for a fit on `histories`."""
        return functools.partial(pooled_rows, histories)

    def cache_spec(self) -> dict[str, Any]:
        """What a subclass adds to the cache key (nothing here)."""
        return {}

    def cache_entry(self, histories: Mapping[str, pd.DataFrame]) -> tuple[Path, str]:
        """The cache directory of a fit on `histories` and its key: a hash of
        everything the fit depends on."""
        settings = self.settings
        if settings is None:
            raise RuntimeError(f"{self.name}: no tree settings recorded yet")
        ends = {f.index[-1] for f in histories.values()}
        if len(ends) != 1:
            raise ValueError(f"histories end on different sessions: {sorted(ends)}")
        refit = pd.Timestamp(ends.pop())
        key = spec_hash(
            {
                "data": data_hash(histories),
                "settings": settings.as_dict(),
                "features": list(self.features(histories)),
                "scale_window": SCALE_WINDOW,
                "levels": list(QUANTILES),
                "horizons": MAX_HORIZON,
                "xgboost": xgboost_version(),
                "model": [self.name, self.version],
            }
            | self.cache_spec()
        )
        directory = (
            self._models_dir
            / f"{self.name}-v{self.version}"
            / f"{refit.date()}-{key[:12]}"
        )
        return directory, key

    def fit_pooled(self, histories: Mapping[str, pd.DataFrame]) -> None:
        """Train on every stock's history up to the refit date, or load the
        boosters of an identical earlier fit."""
        if tuple(sorted(histories)) != self._tickers:
            raise ValueError(
                f"{self.name} is trained on {list(self._tickers)}, "
                f"got {sorted(histories)}"
            )
        settings = self.settings
        if settings is None:
            raise RuntimeError(
                f"{self.name}: no tree settings recorded yet; run "
                "`fintech-larper xgboost-validate` first (spec §3)"
            )
        directory, key = self.cache_entry(histories)
        refit = pd.Timestamp(next(iter(histories.values())).index[-1])
        record_path = directory / RECORD
        if self.load_cached(histories):
            self._fits.append(_Fit(directory))
            log.info("%s %s: loaded cached boosters", self.name, refit.date())
            return

        t0 = time.perf_counter()
        files: dict[str, str] = {}
        rows_per_horizon: dict[str, dict[str, int]] = {}
        dropped_per_horizon: dict[str, dict[str, int]] = {}
        parts_per_horizon: dict[str, dict[str, dict[str, int]]] = {}
        directory.mkdir(parents=True, exist_ok=True)
        source = self.row_source(histories)
        for h, name in enumerate(BOOSTER_FILES, start=1):
            # Only rows whose target t+h is in the histories, which the
            # runner cut at the refit date.
            rows = source(h)
            booster = train_booster(rows, settings)
            booster.save_model(directory / name)
            files[name] = file_sha256(directory / name)
            rows_per_horizon[str(h)] = rows.counts()
            if rows.dropped is not None:
                dropped_per_horizon[str(h)] = dict(rows.dropped)
            if rows.parts is not None:
                parts_per_horizon[str(h)] = {k: dict(v) for k, v in rows.parts.items()}
        seconds = time.perf_counter() - t0
        record = {
            "model": self.name,
            "version": self.version,
            "refit_date": refit.date().isoformat(),
            "key": key,
            "data_sha256": data_hash(histories),
            "features": list(self.features(histories)),
            "settings": settings.as_dict(),
            "xgboost": xgboost_version(),
            "rows": rows_per_horizon,
            **({"rows_dropped": dropped_per_horizon} if dropped_per_horizon else {}),
            **({"rows_by_part": parts_per_horizon} if parts_per_horizon else {}),
            "files": files,
            "train_seconds": seconds,
        }
        write_json(record_path, record)
        log.info("%s %s: trained in %.1fs", self.name, refit.date(), seconds)
        # Every stock forecasts with boosters read back from disk, trained or
        # not, so all five use identical models.
        self._load(directory)
        self._fits.append(_Fit(directory, trained=True))

    def load_cached(self, histories: Mapping[str, pd.DataFrame]) -> bool:
        """Load the boosters of an earlier fit on `histories`, after checking
        its key and files; False if there is none."""
        directory, key = self.cache_entry(histories)
        record_path = directory / RECORD
        if not record_path.exists():
            return False
        record = json.loads(record_path.read_text())
        check_cached(
            directory,
            key,
            record["key"],
            [(name, record["files"].get(name)) for name in BOOSTER_FILES],
        )
        self._load(directory)
        return True

    def group_gain(self) -> dict[str, float]:
        """The total gain of each feature group (`feature_groups`) over the
        loaded boosters of all 20 horizons (V3 spec §4)."""
        if not self._boosters:
            raise RuntimeError(f"{self.name}: no boosters loaded")
        groups = self.feature_groups
        group_of = {f: g for g, names in groups.items() for f in names}
        totals = dict.fromkeys(groups, 0.0)
        for booster in self._boosters:
            for name, gain in booster.get_score(importance_type="total_gain").items():
                totals[group_of[name]] += gain
        return totals

    def _load(self, directory: Path) -> None:
        import xgboost as xgb

        self._boosters = []
        for name in BOOSTER_FILES:
            booster = xgb.Booster(model_file=directory / name)
            booster.set_param({"nthread": THREADS})
            self._boosters.append(booster)

    def artifacts(self) -> list[Path]:
        return [fit.directory / RECORD for fit in self._fits]

    def predict(self, history: pd.DataFrame, horizon: int) -> np.ndarray:
        if not self._boosters:
            raise RuntimeError(f"{self.name}: predict called before fit")
        if horizon > len(self._boosters):
            raise ValueError(f"{self.name} forecasts up to {MAX_HORIZON} sessions")
        tail = history.iloc[-LOOKBACK:]
        if len(tail) < LOOKBACK:
            raise ValueError(f"{self.name} needs {LOOKBACK} sessions of history")
        row = feature_frame(tail).iloc[-1]
        x = row[list(feature_names(tail.columns))].to_numpy(dtype=float)[None, :]
        if not np.isfinite(x).all():
            raise ValueError(f"{self.name}: non-finite features at {tail.index[-1]}")
        close = float(tail["close"].iloc[-1])
        out = np.empty((horizon, len(QUANTILES)))
        for h in range(1, horizon + 1):
            q = self._boosters[h - 1].inplace_predict(x)[0]
            out[h - 1] = close * np.exp(q * row["scale"] * np.sqrt(h) / 100)
        return out


# --- Inner validation (spec §3) -------------------------------------------------


def inner_split(
    histories: Mapping[str, pd.DataFrame], horizon: int
) -> tuple[Rows, Rows]:
    """Training rows whose target session is on or before 2020-06-30;
    validation rows at the origins whose 20 forecast sessions all fall in
    2020-07-01 → 2021-12-31 (the same origins for every horizon)."""
    upto = {t: f.loc[: pd.Timestamp(TRAIN_END)] for t, f in histories.items()}
    train = pooled_rows(
        {t: f.loc[: pd.Timestamp(INNER_TRAIN_END)] for t, f in upto.items()}, horizon
    )
    start = pd.Timestamp(INNER_VALID_START)
    valid = pooled_rows(
        upto,
        horizon,
        keep=lambda table: (table["first"] >= start) & table["last"].notna(),
    )
    return train, valid


def grid() -> list[tuple[int, float]]:
    """(max_depth, min_child_weight) pairs; every one is scored at each of
    GRID_ROUNDS by truncating one GRID_ROUNDS[-1]-round fit, which equals a
    fit with that many rounds."""
    return [(d, m) for d in GRID_DEPTHS for m in GRID_MIN_CHILD_WEIGHTS]


def select(results: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """The lowest validation CRPS among the seed-0 grid entries; ties at
    TIE_DECIMALS go to fewer rounds, then shallower trees, then the larger
    minimum leaf weight (the simpler model each time)."""
    candidates = [r for r in results if r["seed"] == SEED]
    if not candidates:
        raise ValueError("no grid results")
    return min(
        candidates,
        key=lambda r: (
            round(r["valid_crps"], TIE_DECIMALS),
            r["rounds"],
            r["max_depth"],
            -r["min_child_weight"],
        ),
    )


def gaussian_reference(valid: Rows) -> float:
    """CRPS of standard normal quantiles of the scaled target: a random walk
    whose daily std is σ_t. A reference, not a candidate."""
    z = np.array([NormalDist().inv_cdf(t) for t in QUANTILES])
    return crps(np.broadcast_to(z, (len(valid), len(z))), valid.y)


def inner_validation(
    histories: Mapping[str, pd.DataFrame],
    on_result: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run the pre-registered grid, then the selected entry with the extra
    seeds. A grid entry's score is its CRPS averaged over the 20 horizons."""
    horizons = range(1, MAX_HORIZON + 1)
    splits = {h: inner_split(histories, h) for h in horizons}
    results: list[dict[str, Any]] = []

    def score(booster, valid: Rows, rounds: int) -> float:
        return crps(
            booster.inplace_predict(valid.x, iteration_range=(0, rounds)), valid.y
        )

    for depth, weight in grid():
        settings = TreeSettings(depth, weight, max(GRID_ROUNDS))
        by_rounds: dict[int, list[float]] = {r: [] for r in GRID_ROUNDS}
        t0 = time.perf_counter()
        for h in horizons:
            train, valid = splits[h]
            booster = train_booster(train, settings)
            for rounds in GRID_ROUNDS:
                by_rounds[rounds].append(score(booster, valid, rounds))
        seconds = time.perf_counter() - t0
        for rounds, losses in by_rounds.items():
            entry = {
                "max_depth": depth,
                "min_child_weight": weight,
                "rounds": rounds,
                "seed": SEED,
                "valid_crps": float(np.mean(losses)),
                "by_horizon": losses,
                "fit_seconds": seconds,  # the 20 fits at the largest round count
            }
            results.append(entry)
            if on_result:
                on_result(entry)
        log.info("inner validation: depth %d, min_child_weight %g done", depth, weight)

    best = select(results)
    for seed in SEED_REPEATS:
        settings = TreeSettings(
            best["max_depth"], best["min_child_weight"], best["rounds"], seed=seed
        )
        t0 = time.perf_counter()
        losses = []
        for h in horizons:
            train, valid = splits[h]
            losses.append(score(train_booster(train, settings), valid, settings.rounds))
        entry = {
            "max_depth": settings.max_depth,
            "min_child_weight": settings.min_child_weight,
            "rounds": settings.rounds,
            "seed": seed,
            "valid_crps": float(np.mean(losses)),
            "by_horizon": losses,
            "fit_seconds": time.perf_counter() - t0,
        }
        results.append(entry)
        if on_result:
            on_result(entry)

    same = [
        r["valid_crps"]
        for r in results
        if (r["max_depth"], r["min_child_weight"], r["rounds"])
        == (best["max_depth"], best["min_child_weight"], best["rounds"])
    ]
    ranked = sorted(r["valid_crps"] for r in results if r["seed"] == SEED)
    reference = [gaussian_reference(splits[h][1]) for h in horizons]
    return {
        "train_rows": {"h1": splits[1][0].counts(), "h20": splits[20][0].counts()},
        "valid_rows": splits[1][1].counts(),
        "gaussian_valid_crps": float(np.mean(reference)),
        "gaussian_by_horizon": reference,
        "results": results,
        "selected": {
            "max_depth": best["max_depth"],
            "min_child_weight": best["min_child_weight"],
            "rounds": best["rounds"],
        },
        "seed_spread": max(same) - min(same),
        "gap_to_runner_up": ranked[1] - ranked[0] if len(ranked) > 1 else None,
    }


def inner_score(
    histories: Mapping[str, pd.DataFrame], settings: TreeSettings
) -> dict[str, Any]:
    """The validation CRPS of one fixed configuration on the inner split,
    for each horizon and averaged over them (V2 spec §3's inner check: the
    same settings on the V1 and the V2 features). Selects nothing."""
    losses = []
    for h in range(1, MAX_HORIZON + 1):
        train, valid = inner_split(histories, h)
        booster = train_booster(train, settings)
        losses.append(crps(booster.inplace_predict(valid.x), valid.y))
    return {
        "features": list(train.features),
        "train_rows": train.counts(),
        "valid_rows": valid.counts(),
        "valid_crps": float(np.mean(losses)),
        "by_horizon": losses,
    }
