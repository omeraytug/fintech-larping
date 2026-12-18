"""XGBoost with the earnings treatment (docs/XGBOOST_EARN_SPEC.md).

XGBoost V3 (`models.xgb`) with two changes taken from `cc60-earn`
(`models.vol_baselines`):

* the target is scaled by `cc60-earn`'s h-session std instead of σ_t·√h,
  `y = 100·ln(P(t+h)/P(t)) / √V(t,h)`, with
  `V(t,h) = h·σᶜ² + w(t,h)·(m − σᶜ²)`: σᶜ² the variance of the last 60
  non-earnings returns, m the mean squared return of every past earnings
  session, w(t,h) the probability that the next release falls in
  t+1 … t+h (spec §3.2);
* two features say where that scale comes from: `earn_w = w(t,h)` and
  `earn_size = ln(m / σᶜ²)` (spec §3.3).

Rows where `cc60-earn` refuses a forecast (fewer than 8 past earnings
sessions or estimate errors, or fewer than 60 normal sessions) are left out
of training (spec §3.4, D4). Every row's σᶜ², m and w are as of its own
session, computed on the rows up to it only.

`xgboost-earn-early` (docs/XGBOOST_EARN_EARLY_SPEC.md) also trains on the
early rows that cannot hold a release, w(t,h) = 0 from at least one past
estimate error, scaled by σᶜ·√h. Its forecasts are xgboost-earn's.
"""

import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from fintech_larper.config import MAX_HORIZON, QUANTILES
from fintech_larper.models import xgb
from fintech_larper.models.vol_baselines import (
    MIN_EVENTS,
    WINDOW,
    close_variance,
    daily_terms,
    estimate_errors,
    jump_variance,
    release_probabilities,
    require_earnings_columns,
)

NAME = "xgboost-earn"
JUMP_FEATURES: tuple[str, ...] = ("earn_w", "earn_size")
W_COLUMNS: tuple[str, ...] = tuple(f"w{h}" for h in range(1, MAX_HORIZON + 1))


# --- cc60-earn's quantities, as of every session -------------------------------


def earnings_asof(history: pd.DataFrame, min_events: int = MIN_EVENTS) -> pd.DataFrame:
    """σᶜ² (`var_c`), m (`jump`) and w(t,h) (`w1` … `w20`) of every session
    t, each computed from the rows up to t only, as `cc60-earn` would
    compute them on `history.iloc[: t + 1]`. NaN where `cc60-earn` would
    refuse the forecast. A `min_events` below cc60-earn's 8 relaxes its
    minimum of past earnings sessions and estimate errors (xgboost-earn-early's
    early rows); the values are otherwise the same."""
    if min_events < 1:
        raise ValueError("min_events must be at least 1")
    require_earnings_columns(history, NAME)
    n = len(history)
    terms = daily_terms(history)  # rows 1 … n−1
    earn = terms.earn

    # σᶜ²: the last WINDOW non-earnings returns among rows 1 … t.
    normal_r = terms.r[~earn]
    normal_seen = np.concatenate([[0], np.cumsum(~earn)])  # per row t
    var_c = np.full(n, np.nan)
    if len(normal_r) >= WINDOW:
        by_end = np.var(sliding_window_view(normal_r, WINDOW), axis=-1, ddof=1)
        ok = normal_seen >= WINDOW
        var_c[ok] = by_end[normal_seen[ok] - WINDOW]

    # m: the mean squared return of the earnings sessions among rows 1 … t.
    moves = terms.r[earn]
    events_seen = np.concatenate([[0], np.cumsum(earn)])
    by_count = np.full(len(moves) + 1, np.nan)
    for k in range(min_events, len(moves) + 1):
        by_count[k] = np.mean(moves[:k] ** 2)  # as jump_variance on k moves
    jump = by_count[events_seen]

    # w(t,h): release_probabilities' "errors" timing, for every row at once.
    since = history["earn_since"].to_numpy()
    upcoming = history["earn_next"].to_numpy()
    errors = estimate_errors(since, upcoming)  # one per pair of events, in order
    events = np.flatnonzero(since == 0)
    rows = np.arange(n)
    n_errors = np.maximum(np.searchsorted(events, rows, side="right") - 1, 0)
    last = rows - since.astype(int)
    offset = last + upcoming[np.maximum(last, 0)].astype(int) - rows
    k = offset[:, None] + errors[None, :]  # release session t + k per past error
    usable = (np.arange(len(errors))[None, :] < n_errors[:, None]) & (k >= 1)
    counts = np.stack(
        [(usable & (k == j)).sum(axis=1) for j in range(1, MAX_HORIZON + 1)], axis=1
    )
    total = usable.sum(axis=1)
    none_after = total == 0  # no past error reaches past t: all mass on t + 1
    counts[none_after, 0] = 1
    total[none_after] = 1
    w = np.cumsum(counts / total[:, None], axis=1)
    w[(n_errors < min_events) | (last < 0)] = np.nan

    table = pd.DataFrame(w, index=history.index, columns=list(W_COLUMNS))
    table.insert(0, "jump", jump)
    table.insert(0, "var_c", var_c)
    return table


def cc60_quantities(
    history: pd.DataFrame, horizon: int
) -> tuple[float, float, np.ndarray]:
    """σᶜ², m and w(t,1 … horizon) at the last row of `history`, through
    `cc60-earn`'s own functions (CloseVolEarningsForecaster.log_quantiles)."""
    require_earnings_columns(history, NAME)
    terms = daily_terms(history)
    var_c = close_variance(terms.normal().last(WINDOW))
    jump = jump_variance(terms)
    p = release_probabilities(
        history["earn_since"].to_numpy(), history["earn_next"].to_numpy(), horizon
    )
    return var_c, jump, np.cumsum(p)


def window_variance(var_c, jump, w, horizon: int):
    """V(t,h) = h·σᶜ² + w·(m − σᶜ²): the variance of cc60-earn's h-session
    mixture."""
    return horizon * var_c + w * (jump - var_c)


def jump_size(var_c, jump):
    """earn_size = ln(m / σᶜ²)."""
    return np.log(jump / var_c)


# --- Training rows ---------------------------------------------------------------


def earn_examples(
    frame: pd.DataFrame, horizon: int, asof: pd.DataFrame
) -> pd.DataFrame:
    """`xgb.examples` with the jump features and `y` scaled by √V(t,h), on
    the rows where `cc60-earn` gives a forecast; `y_sigma` keeps V3's target
    and `usable` marks those rows (the others are still returned)."""
    table = xgb.examples(frame, horizon)
    a = asof.reindex(table.index)
    log_c = pd.Series(100 * np.log(frame["close"].to_numpy(dtype=float)), frame.index)
    move = (log_c.shift(-horizon) - log_c).reindex(table.index).to_numpy()
    var_c, jump, w = (
        a["var_c"].to_numpy(),
        a["jump"].to_numpy(),
        a[f"w{horizon}"].to_numpy(),
    )
    table["earn_w"] = w
    table["earn_size"] = jump_size(var_c, jump)
    table["y_sigma"] = table["y"]
    table["y"] = move / np.sqrt(window_variance(var_c, jump, w, horizon))
    table["usable"] = np.isfinite(var_c) & np.isfinite(jump) & np.isfinite(w)
    return table


def add_early_quiet(
    table: pd.DataFrame, frame: pd.DataFrame, horizon: int, early: pd.DataFrame
) -> pd.DataFrame:
    """`earn_examples`' table with xgboost-earn-early's early quiet rows
    (XGBOOST_EARN_EARLY_SPEC.md §3.1): rows `cc60-earn` refuses, but where
    60 normal sessions, one past earnings session and one past estimate
    error exist and, from those errors, w(t,h) = 0. On them `earn_w` = 0,
    `earn_size` comes from the moves available and `y` is scaled by
    σᶜ·√h, V(t,h) at w = 0. `early` is `earnings_asof` with the relaxed
    minimum; `quiet` marks the rows."""
    a = early.reindex(table.index)
    var_c, jump, w = (
        a["var_c"].to_numpy(),
        a["jump"].to_numpy(),
        a[f"w{horizon}"].to_numpy(),
    )
    quiet = ~table["usable"].to_numpy() & np.isfinite(var_c) & np.isfinite(jump)
    quiet &= w == 0  # NaN compares False
    log_c = pd.Series(100 * np.log(frame["close"].to_numpy(dtype=float)), frame.index)
    move = (log_c.shift(-horizon) - log_c).reindex(table.index).to_numpy()
    table = table.copy()
    table["quiet"] = quiet
    table.loc[quiet, "earn_w"] = 0.0
    table.loc[quiet, "earn_size"] = jump_size(var_c[quiet], jump[quiet])
    table.loc[quiet, "y"] = move[quiet] / np.sqrt(
        window_variance(var_c[quiet], jump[quiet], 0.0, horizon)
    )
    return table


def earn_rows(
    histories: Mapping[str, pd.DataFrame],
    horizon: int,
    asof: Mapping[str, pd.DataFrame],
    target: str = "earn",
    early: Mapping[str, pd.DataFrame] | None = None,
) -> xgb.Rows:
    """Every stock's usable examples with a known target, in ticker order.
    `target="earn"`: V3's features plus the jump features, `y` scaled by
    √V(t,h) (xgboost-earn). `target="sigma"`: V3's features and target on
    the same rows (the inner check's row-loss control, spec §3.6). With
    `early` (`earnings_asof` with a relaxed minimum), the early quiet rows
    of `add_early_quiet` are kept too (xgboost-earn-early), and the rows of
    each part are counted."""
    if target not in ("earn", "sigma"):
        raise ValueError(f"unknown target {target!r}")
    if early is not None and target != "earn":
        raise ValueError("early rows need the earn target")
    names = xgb._shared_features(histories)
    if target == "earn":
        names += JUMP_FEATURES
    xs, ys, tickers, origins, dropped = [], [], [], [], {}
    parts: dict[str, dict[str, int]] = {"cc60-earn": {}, "early_quiet": {}}
    for ticker in sorted(histories):
        frame = histories[ticker]
        table = earn_examples(frame, horizon, asof[ticker])
        table = table[table["y_sigma"].notna()]
        keep = table["usable"].to_numpy()
        if early is not None:
            table = add_early_quiet(table, frame, horizon, early[ticker])
            parts["cc60-earn"][ticker] = int(keep.sum())
            parts["early_quiet"][ticker] = int(table["quiet"].sum())
            keep = keep | table["quiet"].to_numpy()
        dropped[ticker] = int((~keep).sum())
        table = table[keep]
        xs.append(table[list(names)].to_numpy())
        ys.append(table["y" if target == "earn" else "y_sigma"].to_numpy())
        tickers.append(np.full(len(table), ticker))
        origins.append(table.index)
    rows = xgb.Rows(
        x=np.concatenate(xs),
        y=np.concatenate(ys),
        ticker=np.concatenate(tickers),
        origin=pd.DatetimeIndex(np.concatenate(origins)),
        features=names,
        dropped=dropped,
        parts=parts if early is not None else None,
    )
    if not len(rows):
        raise ValueError(f"no usable example for horizon {horizon}")
    return rows


def _asof_tables(
    histories: Mapping[str, pd.DataFrame], min_events: int = MIN_EVENTS
) -> dict[str, pd.DataFrame]:
    return {t: earnings_asof(f, min_events) for t, f in histories.items()}


# --- The model ---------------------------------------------------------------------


class XGBoostEarnForecaster(xgb.XGBoostForecaster):
    """XGBoost V3 with cc60-earn's scale as the target scale and the jump
    features (XGBOOST_EARN_SPEC.md §3)."""

    name = NAME
    version = "1"
    feature_groups: ClassVar[Mapping[str, tuple[str, ...]]] = xgb.FEATURE_GROUPS | {
        "jump": JUMP_FEATURES
    }

    def config(self) -> dict[str, Any]:
        return super().config() | {
            "target": "100*ln(P[t+h]/P[t]) / sqrt(V[t,h])",
            "scale": "sqrt(V[t,h]), V[t,h] = h*var_c + w[t,h]*(m - var_c): "
            "cc60-earn's h-session variance (VOL_BASELINES_SPEC.md §3.1)",
            "var_c": f"sample variance (n-1) of the last {WINDOW} non-earnings "
            "daily log returns x100",
            "m": "mean squared daily log return x100 of every past earnings session",
            "w": "P(next release in t+1..t+h): earn_next plus each past estimate "
            "error (cc60-earn's release timing)",
            "jump_features": {
                "earn_w": "w[t,h] (differs by horizon)",
                "earn_size": "ln(m / var_c)",
            },
            "v3_features_scale": "sigma_t, as XGBoost V3 (spec §8 D3)",
            "training_rows": "every session with complete V3 features, t+h <= "
            f"refit date, and cc60-earn's minimum: {MIN_EVENTS} past earnings "
            f"sessions and estimate errors, {WINDOW} normal sessions",
            "min_events": MIN_EVENTS,
        }

    def features(self, histories: Mapping[str, pd.DataFrame]) -> tuple[str, ...]:
        return xgb._shared_features(histories) + JUMP_FEATURES

    def cache_spec(self) -> dict[str, Any]:
        return {
            "scale": "cc60-earn sqrt(V[t,h])",
            "window": WINDOW,
            "min_events": MIN_EVENTS,
        }

    def row_source(
        self, histories: Mapping[str, pd.DataFrame]
    ) -> Callable[[int], xgb.Rows]:
        asof = _asof_tables(histories)  # once per refit, for every horizon
        return lambda h: earn_rows(histories, h, asof)

    def predict(self, history: pd.DataFrame, horizon: int) -> np.ndarray:
        if not self._boosters:
            raise RuntimeError(f"{self.name}: predict called before fit")
        if horizon > len(self._boosters):
            raise ValueError(f"{self.name} forecasts up to {MAX_HORIZON} sessions")
        tail = history.iloc[-xgb.LOOKBACK :]
        if len(tail) < xgb.LOOKBACK:
            raise ValueError(f"{self.name} needs {xgb.LOOKBACK} sessions of history")
        row = xgb.feature_frame(tail).iloc[-1]
        base = row[list(xgb.feature_names(tail.columns))].to_numpy(dtype=float)
        if not np.isfinite(base).all():
            raise ValueError(f"{self.name}: non-finite features at {tail.index[-1]}")
        # The whole history: m and the estimate errors go back to the start.
        var_c, jump, w = cc60_quantities(history, horizon)
        size = jump_size(var_c, jump)
        close = float(history["close"].iloc[-1])
        out = np.empty((horizon, len(QUANTILES)))
        for h in range(1, horizon + 1):
            x = np.append(base, [w[h - 1], size])[None, :]
            q = self._boosters[h - 1].inplace_predict(x)[0]
            s = math.sqrt(window_variance(var_c, jump, w[h - 1], h))
            out[h - 1] = close * np.exp(q * s / 100)
        return out


EARLY_NAME = "xgboost-earn-early"
EARLY_MIN_EVENTS = 1


class XGBoostEarnEarlyForecaster(XGBoostEarnForecaster):
    """xgboost-earn plus the early training rows that cannot hold a release
    (XGBOOST_EARN_EARLY_SPEC.md). Forecasts as xgboost-earn: every backtest
    origin has cc60-earn's minimum, so only the training rows differ."""

    name = EARLY_NAME
    version = "1"

    def config(self) -> dict[str, Any]:
        return super().config() | {
            "training_rows": "xgboost-earn's (cc60-earn's minimum) plus early quiet "
            f"rows: {WINDOW} normal sessions, at least {EARLY_MIN_EVENTS} past "
            "earnings session and estimate error, and w[t,h] = 0 from those "
            "errors; on them earn_w = 0, earn_size from the moves available, "
            "scale sigma_c*sqrt(h)",
            "early_min_events": EARLY_MIN_EVENTS,
        }

    def cache_spec(self) -> dict[str, Any]:
        return super().cache_spec() | {
            "rows": "cc60-earn's plus early quiet rows (w[t,h] = 0)",
            "early_min_events": EARLY_MIN_EVENTS,
        }

    def row_source(
        self, histories: Mapping[str, pd.DataFrame]
    ) -> Callable[[int], xgb.Rows]:
        asof = _asof_tables(histories)
        early = _asof_tables(histories, EARLY_MIN_EVENTS)
        return lambda h: earn_rows(histories, h, asof, early=early)


# --- Inner check models (spec §3.6): one fit, no refit, not in MODELS ------------

INNER_MODELS_DIR = xgb.MODELS_DIR / "inner-check"


class XGBoostEarnInner(XGBoostEarnForecaster):
    """xgboost-earn fit once at the start of the inner validation period."""

    refit_every = None

    def __init__(self, models_dir: Path = INNER_MODELS_DIR, **kwargs) -> None:
        super().__init__(models_dir=models_dir, **kwargs)


class XGBoostEarnEarlyInner(XGBoostEarnEarlyForecaster):
    """xgboost-earn-early fit once at the start of the inner validation
    period (XGBOOST_EARN_EARLY_SPEC.md §4)."""

    refit_every = None

    def __init__(self, models_dir: Path = INNER_MODELS_DIR, **kwargs) -> None:
        super().__init__(models_dir=models_dir, **kwargs)


class XGBoostV3Inner(xgb.XGBoostForecaster):
    """XGBoost V3 (all its rows), fit once."""

    refit_every = None

    def __init__(self, models_dir: Path = INNER_MODELS_DIR, **kwargs) -> None:
        super().__init__(models_dir=models_dir, **kwargs)


class XGBoostV3RowsInner(XGBoostV3Inner):
    """XGBoost V3's features and target on xgboost-earn's rows: the row loss
    alone (spec §8, D5). Inner check only."""

    name = "xgboost-v3-rows"

    def cache_spec(self) -> dict[str, Any]:
        return {"rows": "xgboost-earn's", "window": WINDOW, "min_events": MIN_EVENTS}

    def row_source(
        self, histories: Mapping[str, pd.DataFrame]
    ) -> Callable[[int], xgb.Rows]:
        asof = _asof_tables(histories)
        return lambda h: earn_rows(histories, h, asof, target="sigma")


INNER_MODELS = (XGBoostEarnInner, XGBoostV3Inner, XGBoostV3RowsInner)
EARLY_INNER_MODELS = (XGBoostEarnEarlyInner, XGBoostEarnInner)


def leaf_cover(booster, rows: xgb.Rows, mask: np.ndarray) -> dict[str, Any]:
    """How the trees treat the training rows in `mask` (e.g. the rows that
    may hold a release): per tree, the leaves they reach and those leaves'
    cover per training row. Cover is XGBoost's sum of hessians over the
    subsampled rows, so cover per row below 1 can come from subsampling."""
    import xgboost as xgbm

    data = xgbm.DMatrix(rows.x, feature_names=list(rows.features))
    leaves = booster.predict(data, pred_leaf=True).astype(int)  # (rows, trees)
    trees = booster.trees_to_dataframe()
    trees = trees[trees["Feature"] == "Leaf"]
    cover = dict(zip(zip(trees["Tree"], trees["Node"]), trees["Cover"], strict=True))
    per_row, reached, share = [], [], []
    for tree in range(leaves.shape[1]):
        ids, n = np.unique(leaves[:, tree], return_counts=True)
        per_row += [cover[(tree, int(i))] / c for i, c in zip(ids, n, strict=True)]
        if mask.any():
            held = np.unique(leaves[mask, tree])
            reached.append(len(held))
            for i in held:
                in_leaf = leaves[:, tree] == i
                share.append(float(mask[in_leaf].mean()))
    out: dict[str, Any] = {
        "rows": int(len(rows)),
        "masked_rows": int(mask.sum()),
        "trees": int(leaves.shape[1]),
        "cover_per_row": {
            "min": float(np.min(per_row)),
            "median": float(np.median(per_row)),
            "max": float(np.max(per_row)),
        },
    }
    if reached:
        out["leaves_reached_by_masked_rows"] = {
            "mean": float(np.mean(reached)),
            "max": int(np.max(reached)),
        }
        out["masked_share_of_those_leaves"] = {
            "mean": float(np.mean(share)),
            "max": float(np.max(share)),
        }
    return out
