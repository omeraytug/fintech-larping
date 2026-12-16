"""Baselines scored on the V1 inner split (VOL_BASELINES_SPEC.md §6, D15).

A walk-forward over the inner validation period of V1 spec §3: the origins
whose 20 forecast sessions all fall in 2020-07-01 → 2021-12-31, history
from 2016, refits on the model's own schedule (every `refit_every` origins
from the first origin, on rows up to the refit date), as in a backtest. The
first refit is on 2020-06-30, the end of the inner training period.

Every frame must already end on or before 2021-12-31
(`data.inputs.load_inputs_until`); this module refuses later rows. Scores
are the V1 spec §5 metrics, relative to a baseline with V1's paired block
bootstrap. Reported only: it selects nothing.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from fintech_larper.config import TRAIN_END
from fintech_larper.evaluation.bootstrap import ALL_TICKERS, relative_skill
from fintech_larper.evaluation.metrics import ALL_HORIZONS, QUANTILE_COLUMNS, score
from fintech_larper.evaluation.report import (
    REPORT_HORIZONS,
    relative_by_earnings_window,
)
from fintech_larper.evaluation.runner import generate_forecasts
from fintech_larper.evaluation.walk_forward import forecast_origins
from fintech_larper.models.base import Forecaster
from fintech_larper.models.xgb import INNER_TRAIN_END

INNER_END = TRAIN_END  # the last target session of the inner split


def check_cut(frame: pd.DataFrame) -> None:
    if frame.index.max() > pd.Timestamp(INNER_END):
        raise ValueError(
            f"the inner check reads data up to {INNER_END} only; "
            f"cut the frame first (it ends {frame.index.max().date()})"
        )


def inner_origins(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """From the last session on or before 2020-06-30 to the last one whose
    20th target is on or before 2021-12-31."""
    return forecast_origins(index, train_end=INNER_TRAIN_END, eval_end=INNER_END)


def inner_forecasts(
    model_cls: type[Forecaster], frames: Mapping[str, pd.DataFrame]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Every stock's inner forecasts of one model, scored (`metrics.score`
    rows), and the run's counts (forecasts, fits, crossed quantiles)."""
    for frame in frames.values():
        check_cut(frame)
    parts, counts = [], {"forecasts": 0, "fits": 0, "crossed_quantiles": 0}
    name = model_cls.name
    for ticker, frame in frames.items():
        model = model_cls()
        fc, stats = generate_forecasts(
            model,
            frame,
            inner_origins(frame.index),
            pool=frames if model.pooled else None,
        )
        counts["forecasts"] += stats.forecasts
        counts["fits"] += len(stats.fit_dates)
        counts["crossed_quantiles"] += stats.crossed_quantiles
        close = frame["close"]
        fc = fc.assign(
            model=name,
            ticker=ticker,
            origin_close=close.reindex(fc["origin_date"]).to_numpy(),
            actual=close.reindex(fc["target_date"]).to_numpy(),
        )
        fc[QUANTILE_COLUMNS] = np.vstack(fc["quantiles"].to_numpy())
        parts.append(fc)
    return score(pd.concat(parts, ignore_index=True)), counts


def _skill_rows(skill: pd.DataFrame) -> list[dict[str, Any]]:
    keep = skill[
        (skill["ticker"] == ALL_TICKERS) & skill["horizon"].isin(REPORT_HORIZONS)
    ]
    return [
        {
            "model": r.model,
            "horizon": "h1-20" if r.horizon == ALL_HORIZONS else f"h{r.horizon}",
            "estimate": float(r.estimate),
            "lo": float(r.lo),
            "hi": float(r.hi),
        }
        for r in keep.itertuples()
    ]


def inner_summary(
    scored: pd.DataFrame, baseline: str, earnings: pd.DataFrame | None = None
) -> dict[str, Any]:
    """Relative CRPS against `baseline` at h1, h5, h20 and h1–20 (geometric
    mean of the stocks, 95% paired block-bootstrap interval), per-stock
    relative CRPS over h1–20, mean CRPS per model, and with `earnings`
    events the split by whether the window holds an actual release."""
    skill = relative_skill(scored, "crps", baseline)
    per_stock = skill[
        (skill["ticker"] != ALL_TICKERS) & (skill["horizon"] == ALL_HORIZONS)
    ]
    out: dict[str, Any] = {
        "baseline": baseline,
        "origins_per_stock": int(
            scored.groupby("ticker")["origin_date"].nunique().iloc[0]
        ),
        "first_origin": str(scored["origin_date"].min().date()),
        "last_target": str(scored["target_date"].max().date()),
        "mean_crps": scored.groupby("model")["crps"].mean().to_dict(),
        "relative_crps": _skill_rows(skill),
        "relative_crps_by_stock": [
            {"model": r.model, "ticker": r.ticker, "estimate": float(r.estimate)}
            for r in per_stock.itertuples()
        ],
    }
    if earnings is not None:
        windows = relative_by_earnings_window(scored, earnings, baseline)
        out["relative_crps_by_window"] = [
            {
                "model": r.model,
                "window": r.window,
                "horizon": "h1-20" if r.horizon == ALL_HORIZONS else f"h{r.horizon}",
                "estimate": float(r.estimate),
                "lo": float(r.lo),
                "hi": float(r.hi),
                "share": float(r.share),
            }
            for r in windows.itertuples()
        ]
    return out


def inner_check(
    models: Sequence[type[Forecaster]],
    frames: Mapping[str, pd.DataFrame],
    baseline: str,
    earnings: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Score `models` (the baseline among them) on the inner split."""
    if baseline not in {m.name for m in models}:
        raise ValueError(f"baseline {baseline!r} is not among the models")
    scored, counts = [], {}
    for model_cls in models:
        s, c = inner_forecasts(model_cls, frames)
        scored.append(s)
        counts[model_cls.name] = c
    return inner_summary(pd.concat(scored, ignore_index=True), baseline, earnings) | {
        "counts": counts
    }
