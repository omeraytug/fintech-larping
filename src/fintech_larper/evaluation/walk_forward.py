"""Expanding-window walk-forward with daily origins (V1 spec §3).

Leakage guard: a model only ever receives `history`, the rows with
`session_date <= origin`. Future values never pass through this module; the
runner knows only the *dates* of the targets, and the scorer (M5) joins the
actual prices later.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date

import pandas as pd

from fintech_larper.config import EVAL_END, MAX_HORIZON, TRAIN_END


def forecast_origins(
    sessions: pd.DatetimeIndex,
    train_end: date = TRAIN_END,
    eval_end: date = EVAL_END,
    horizon: int = MAX_HORIZON,
) -> pd.DatetimeIndex:
    """Every session from the last training session up to the last origin
    whose `t + horizon` target is still <= `eval_end`."""
    sessions = sessions[sessions <= pd.Timestamp(eval_end)]
    in_train = sessions[sessions <= pd.Timestamp(train_end)]
    if in_train.empty:
        raise ValueError("No sessions in the training period")
    first = len(in_train) - 1
    last = len(sessions) - 1 - horizon
    if last < first:
        raise ValueError("Evaluation period is shorter than the horizon")
    return sessions[first : last + 1]


def refit_dates(origins: pd.DatetimeIndex, every: int | None) -> pd.DatetimeIndex:
    """Origins at which a model is (re)fit.

    `every=None` means fit once, at the first origin (frozen models, or
    models without parameters).
    """
    if every is None:
        return origins[:1]
    if every < 1:
        raise ValueError("refit interval must be >= 1")
    return origins[::every]


def latest_refit(refits: pd.DatetimeIndex, origin: pd.Timestamp) -> pd.Timestamp:
    """The most recent refit date at or before `origin`."""
    pos = refits.searchsorted(origin, side="right") - 1
    if pos < 0:
        raise ValueError(f"No refit date at or before {origin.date()}")
    return refits[pos]


@dataclass(frozen=True)
class Window:
    origin: pd.Timestamp
    history: pd.DataFrame  # rows with session_date <= origin (a copy)
    target_dates: pd.DatetimeIndex  # the next `horizon` sessions


def history_until(frame: pd.DataFrame, until: pd.Timestamp) -> pd.DataFrame:
    """Copy of the rows with index <= `until` (frame is indexed by session)."""
    return frame.loc[:until].copy()


def iter_windows(
    frame: pd.DataFrame,
    origins: pd.DatetimeIndex,
    horizon: int = MAX_HORIZON,
) -> Iterator[Window]:
    """Yield one window per origin. `frame` is indexed by session_date."""
    if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
        raise ValueError("frame index must be sorted, unique session dates")
    positions = frame.index.get_indexer(origins)
    if (positions < 0).any():
        raise ValueError("Some origins are not sessions in the frame")
    for origin, pos in zip(origins, positions, strict=True):
        targets = frame.index[pos + 1 : pos + 1 + horizon]
        if len(targets) < horizon:
            raise ValueError(f"Not enough sessions after {origin.date()}")
        yield Window(
            origin=origin,
            history=frame.iloc[: pos + 1].copy(),
            target_dates=targets,
        )
