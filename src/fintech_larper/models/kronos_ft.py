"""Kronos-base, fine-tuned (V1 spec §3, "Kronos fine-tuned").

At each refit date one model is fine-tuned from the pretrained Kronos-base
weights on the five stocks together (a `pooled` model), and then forecasts
exactly like the zero-shot model: same context, sampling, seeds and paths.

Training follows the task inference performs ("train as you infer"):

* a sample is a 60-session window: 40 context sessions and the next 20;
* it is z-scored with its context's statistics only (the predictor's own
  formula) and clipped at ±5, so no position is normalized with its own
  future;
* the loss counts only the 20 forecast positions.

The tokenizer is frozen; every predictor parameter is trained. The learning
rate and number of steps come from a pre-registered inner validation on data
up to 2021-12-31 (`inner_validation`); until they are recorded below, the
model refuses to fit.

Weights are cached under `data/models/`, keyed by a hash of the training
data and settings, so the other stocks of a run and a resumed run load them
instead of training again. This module needs no torch; the training loop is
in `kronos_train` and is imported on first use.
"""

import functools
import hashlib
import json
import logging
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from fintech_larper.config import MAX_HORIZON, SYMBOLS, TRAIN_END
from fintech_larper.models.gpu import default_device
from fintech_larper.models.kronos import (
    CHECKPOINT,
    CLIP,
    CONTEXT,
    GROUP,
    REVISION,
    TOKENIZER,
    TOKENIZER_REVISION,
    VENDOR_COMMIT,
    Backend,
    KronosForecaster,
)

log = logging.getLogger(__name__)

FORECAST = MAX_HORIZON  # sessions after the context with a loss
WINDOW = CONTEXT + FORECAST  # 60 sessions per training sample
REFIT_EVERY = 240  # origins between refits (spec §3)

# The columns and calendar features the official predictor builds.
PRICE_COLUMNS = ("open", "high", "low", "close")
TIME_FEATURES = ("minute", "hour", "weekday", "day", "month")

# Inner validation (spec §3), on data up to TRAIN_END only.
INNER_TRAIN_END = date(2020, 6, 30)
INNER_VALID_START = date(2020, 7, 1)
GRID_LEARNING_RATES = (1e-6, 1e-5, 4e-5)
GRID_STEPS = (500, 1000, 2000, 4000)
SEED = 0
SEED_REPEATS = (1, 2)
VALID_SEED = 0  # the sampled coarse sub-token in the validation loss
TIE_DECIMALS = 4

# The inner validation's choice, recorded in the spec changelog (2026-12-07,
# "M9 inner validation") before any refit was trained. If None, the model
# refuses to fit.
LEARNING_RATE: float | None = 1e-5
STEPS: int | None = 500

MODELS_DIR = Path("data/models")  # gitignored, like all of data/
RECORD = "training.json"  # written last: its presence marks a finished fit


@dataclass(frozen=True)
class TrainSettings:
    """Everything that shapes a fine-tune (the authors' optimizer, from
    `finetune/train_predictor.py`, apart from rate and steps)."""

    learning_rate: float
    steps: int
    seed: int = SEED
    batch: int = 50
    betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = 0.1
    pct_start: float = 0.03
    div_factor: float = 10.0
    grad_clip: float = 3.0
    context: int = CONTEXT
    forecast: int = FORECAST
    clip: float = CLIP

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["betas"] = list(self.betas)
        return d


def selected_settings() -> TrainSettings | None:
    """The configuration the inner validation chose, once recorded."""
    if LEARNING_RATE is None or STEPS is None:
        return None
    return TrainSettings(LEARNING_RATE, STEPS)


# --- Training windows ----------------------------------------------------------


@dataclass(frozen=True)
class Windows:
    """Training or validation samples, ready for the model.

    `x`: (n, WINDOW, 6) float32, open/high/low/close/volume/amount z-scored
    with each window's context statistics and clipped. `stamps`: (n, WINDOW,
    5) float32 calendar features. `ticker` and `last` (the last session)
    identify each window.
    """

    x: np.ndarray
    stamps: np.ndarray
    ticker: np.ndarray
    last: pd.DatetimeIndex

    def __len__(self) -> int:
        return len(self.x)

    def counts(self) -> dict[str, int]:
        names, counts = np.unique(self.ticker, return_counts=True)
        return {str(n): int(c) for n, c in zip(names, counts, strict=True)}


def features(frame: pd.DataFrame) -> np.ndarray:
    """The predictor's six input columns, float32: prices, then volume and
    amount, zero-filled without volume (V1), as `KronosPredictor` does."""
    prices = frame[list(PRICE_COLUMNS)].to_numpy(dtype=np.float64)
    if "volume" in frame:
        volume = frame["volume"].to_numpy(dtype=np.float64)
        amount = volume * prices.mean(axis=1)
    else:
        volume = amount = np.zeros(len(frame))
    return np.column_stack([prices, volume, amount]).astype(np.float32)


def time_features(dates: pd.DatetimeIndex) -> np.ndarray:
    """The predictor's calendar features (`calc_time_stamps`), float32."""
    return np.column_stack([getattr(dates, name) for name in TIME_FEATURES]).astype(
        np.float32
    )


def normalize(x: np.ndarray, context: int = CONTEXT, clip: float = CLIP) -> np.ndarray:
    """Z-score windows (..., length, columns) with the statistics of their
    first `context` rows only, as the predictor normalizes a context, and
    clip. Rows after the context share those statistics."""
    past = x[..., :context, :]
    mean = past.mean(axis=-2, keepdims=True)
    std = past.std(axis=-2, keepdims=True)
    return np.clip((x - mean) / (std + 1e-5), -clip, clip).astype(np.float32)


def build_windows(
    histories: Mapping[str, pd.DataFrame],
    first_target: date | None = None,
    last: date | None = None,
) -> Windows:
    """Every WINDOW-session window of every stock, in ticker order.

    Kept: windows whose last session is <= `last` and, if given, whose first
    forecast session (the one after the context) is >= `first_target`.
    """
    xs, stamps, tickers, lasts = [], [], [], []
    for ticker in sorted(histories):
        frame = histories[ticker]
        if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
            raise ValueError(f"{ticker}: index must be sorted, unique sessions")
        if len(frame) < WINDOW:
            continue
        values = features(frame)
        dates = pd.DatetimeIndex(frame.index)
        cal = time_features(dates)
        starts = np.arange(len(frame) - WINDOW + 1)
        keep = np.ones(len(starts), dtype=bool)
        if last is not None:
            keep &= dates[starts + WINDOW - 1] <= pd.Timestamp(last)
        if first_target is not None:
            keep &= dates[starts + CONTEXT] >= pd.Timestamp(first_target)
        starts = starts[keep]
        if not len(starts):
            continue
        rows = starts[:, None] + np.arange(WINDOW)
        xs.append(normalize(values[rows]))
        stamps.append(cal[rows])
        tickers.append(np.full(len(starts), ticker))
        lasts.append(dates[starts + WINDOW - 1])
    if not xs:
        raise ValueError("no complete window in the histories")
    return Windows(
        x=np.concatenate(xs),
        stamps=np.concatenate(stamps),
        ticker=np.concatenate(tickers),
        last=pd.DatetimeIndex(np.concatenate(lasts)),
    )


def data_hash(histories: Mapping[str, pd.DataFrame]) -> str:
    """sha256 of the training data: tickers, sessions and values."""
    digest = hashlib.sha256()
    for ticker in sorted(histories):
        frame = histories[ticker]
        digest.update(ticker.encode())
        digest.update(",".join(frame.columns).encode())
        digest.update(pd.DatetimeIndex(frame.index).asi8.tobytes())
        digest.update(np.ascontiguousarray(frame.to_numpy(dtype=float)).tobytes())
    return digest.hexdigest()


def fit_key(histories: Mapping[str, pd.DataFrame], settings: TrainSettings) -> str:
    """What a fine-tune depends on: the data, the settings, and the pinned
    code, checkpoint and tokenizer."""
    spec = {
        "data": data_hash(histories),
        "settings": settings.as_dict(),
        "code": VENDOR_COMMIT,
        "checkpoint": [CHECKPOINT, REVISION],
        "tokenizer": [TOKENIZER, TOKENIZER_REVISION],
    }
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# --- The model -------------------------------------------------------------------


@dataclass
class TrainLog:
    losses: list[float]  # training loss at every step
    seconds: float


class Trainer(Backend, Protocol):
    """A Kronos backend whose predictor weights can be fine-tuned."""

    def reset(self) -> None:
        """Load the pretrained weights."""
        ...

    def train(self, windows: Windows, settings: TrainSettings) -> TrainLog:
        """Fine-tune from the pretrained weights; keep the result loaded."""
        ...

    def loss(self, windows: Windows, seed: int) -> float:
        """The training loss of the loaded weights over `windows`, without
        dropout (the coarse sub-token is still sampled, seeded)."""
        ...

    def save(self, directory: Path) -> Path:
        """Write the loaded weights; return the weights file."""
        ...

    def load(self, weights: Path) -> None: ...


@functools.cache
def _shared_trainer(device: str) -> Trainer:
    """One trainable copy of the weights per process and device."""
    from fintech_larper.models.kronos_train import KronosTrainer

    return KronosTrainer(device)


@dataclass
class _Fit:
    key: str
    directory: Path
    trained: bool = False


class KronosFineTunedForecaster(KronosForecaster):
    """Kronos-base fine-tuned on the five stocks at every refit (V1 spec §3)."""

    name = "kronos-base-ft"
    version = "1"
    refit_every = REFIT_EVERY
    pooled = True

    def __init__(
        self,
        backend: Trainer | None = None,
        device: str | None = None,
        settings: TrainSettings | None = None,
        models_dir: Path = MODELS_DIR,
        tickers: Sequence[str] = SYMBOLS,
    ) -> None:
        super().__init__(backend, device)
        self._settings = settings
        self._models_dir = models_dir
        self._tickers = tuple(sorted(tickers))
        self._fits: list[_Fit] = []

    @property
    def settings(self) -> TrainSettings | None:
        return self._settings or selected_settings()

    def config(self) -> dict[str, Any]:
        s = self.settings
        return super().config() | {
            "fine_tuning": {
                "from": "the pretrained checkpoint above, at every refit",
                "pooled": list(self._tickers),
                "trained": "every predictor parameter; tokenizer frozen",
                "windows": f"{CONTEXT} context + {FORECAST} sessions, every "
                "start, last session <= refit date",
                "normalization": "context statistics only, clipped",
                "loss": f"the {FORECAST} forecast positions only",
                "optimizer": "AdamW",
                "schedule": "OneCycleLR",
                "settings": s.as_dict() if s else None,
            }
        }

    def _model(self) -> Trainer:
        if self._backend is None:
            self._backend = _shared_trainer(self._device or default_device(GROUP))
        return self._backend

    def fit(self, history: pd.DataFrame) -> None:
        raise TypeError(f"{self.name} is pooled: the runner calls fit_pooled")

    def fit_pooled(self, histories: Mapping[str, pd.DataFrame]) -> None:
        """Fine-tune on every stock's history up to the refit date, or load
        the weights of an identical earlier fine-tune."""
        if tuple(sorted(histories)) != self._tickers:
            raise ValueError(
                f"{self.name} is trained on {list(self._tickers)}, "
                f"got {sorted(histories)}"
            )
        settings = self.settings
        if settings is None:
            raise RuntimeError(
                f"{self.name}: no learning rate and steps recorded yet; run "
                "`fintech-larper kronos-ft-validate` first (spec §3)"
            )
        ends = {f.index[-1] for f in histories.values()}
        if len(ends) != 1:
            raise ValueError(f"histories end on different sessions: {sorted(ends)}")
        refit = pd.Timestamp(ends.pop())

        key = fit_key(histories, settings)
        directory = (
            self._models_dir
            / f"{self.name}-v{self.version}"
            / f"{refit.date()}-{key[:12]}"
        )
        backend = self._model()
        record_path = directory / RECORD
        if record_path.exists():
            record = json.loads(record_path.read_text())
            weights = directory / record["weights"]
            if record["key"] != key or file_sha256(weights) != record["sha256"]:
                raise RuntimeError(f"cached weights in {directory} do not match")
            backend.load(weights)
            self._fits.append(_Fit(key, directory))
            log.info("%s %s: loaded cached weights", self.name, refit.date())
            return

        windows = build_windows(histories)
        if windows.last.max() > refit:
            raise RuntimeError("a training window ends after the refit date")
        log.info(
            "%s %s: fine-tuning on %d windows, %d steps",
            self.name,
            refit.date(),
            len(windows),
            settings.steps,
        )
        result = backend.train(windows, settings)
        weights = backend.save(directory)
        _write_json(
            record_path,
            {
                "model": self.name,
                "version": self.version,
                "refit_date": refit.date().isoformat(),
                "key": key,
                "data_sha256": data_hash(histories),
                "settings": settings.as_dict(),
                "windows": windows.counts(),
                "first_session": min(f.index[0] for f in histories.values())
                .date()
                .isoformat(),
                "weights": weights.name,
                "sha256": file_sha256(weights),
                "train_seconds": result.seconds,
                "losses": result.losses,
            },
        )
        self._fits.append(_Fit(key, directory, trained=True))

    def artifacts(self) -> list[Path]:
        return [fit.directory / RECORD for fit in self._fits]


def _write_json(path: Path, data: Any) -> None:
    """Write atomically, so a crash never leaves a half-written record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


# --- Inner validation (spec §3) -------------------------------------------------


def inner_split(histories: Mapping[str, pd.DataFrame]) -> tuple[Windows, Windows]:
    """Training windows ending by 2020-06-30; validation windows whose 20
    forecast sessions all fall in 2020-07-01 → 2021-12-31."""
    upto = {t: f.loc[: pd.Timestamp(TRAIN_END)] for t, f in histories.items()}
    train = build_windows(upto, last=INNER_TRAIN_END)
    valid = build_windows(upto, first_target=INNER_VALID_START, last=TRAIN_END)
    return train, valid


def grid() -> list[TrainSettings]:
    return [
        TrainSettings(lr, steps) for lr in GRID_LEARNING_RATES for steps in GRID_STEPS
    ]


def select(results: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """The lowest validation loss among the seed-0 grid entries; ties at
    TIE_DECIMALS go to fewer steps, then the lower learning rate."""
    candidates = [r for r in results if r["seed"] == SEED]
    if not candidates:
        raise ValueError("no grid results")
    return min(
        candidates,
        key=lambda r: (
            round(r["valid_loss"], TIE_DECIMALS),
            r["steps"],
            r["learning_rate"],
        ),
    )


def inner_validation(
    histories: Mapping[str, pd.DataFrame],
    backend: Trainer,
    done: Sequence[Mapping[str, Any]] = (),
    on_result: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run the pre-registered grid, then the selected entry with the extra
    seeds. Entries in `done` (from an interrupted run) are not repeated;
    `on_result` sees each new entry as soon as it exists."""
    train, valid = inner_split(histories)
    results = [dict(r) for r in done]

    def run(settings: TrainSettings) -> None:
        if any(
            r["learning_rate"] == settings.learning_rate
            and r["steps"] == settings.steps
            and r["seed"] == settings.seed
            for r in results
        ):
            return
        t0 = time.perf_counter()
        trained = backend.train(train, settings)
        entry = {
            "learning_rate": settings.learning_rate,
            "steps": settings.steps,
            "seed": settings.seed,
            "valid_loss": backend.loss(valid, VALID_SEED),
            "final_train_loss": float(np.mean(trained.losses[-50:])),
            "train_seconds": trained.seconds,
            "seconds": time.perf_counter() - t0,
        }
        results.append(entry)
        log.info("inner validation: %s", entry)
        if on_result:
            on_result(entry)

    backend.reset()
    pretrained = backend.loss(valid, VALID_SEED)
    for settings in grid():
        run(settings)
    best = select(results)
    for seed in SEED_REPEATS:
        run(TrainSettings(best["learning_rate"], best["steps"], seed=seed))

    seeds = [
        r["valid_loss"]
        for r in results
        if r["learning_rate"] == best["learning_rate"] and r["steps"] == best["steps"]
    ]
    ranked = sorted(r["valid_loss"] for r in results if r["seed"] == SEED)
    return {
        "train_windows": train.counts(),
        "valid_windows": valid.counts(),
        "pretrained_valid_loss": pretrained,
        "results": results,
        "selected": {"learning_rate": best["learning_rate"], "steps": best["steps"]},
        "seed_spread": max(seeds) - min(seeds),
        "gap_to_runner_up": ranked[1] - ranked[0] if len(ranked) > 1 else None,
    }
