"""TimesFM-3, zero-shot (V1 spec §3, §4, §7).

The pretrained model is never trained. At every origin it gets the log close
up to the origin as its context and returns its native deciles of the log
close at t+1 … t+h, which `exp()` turns into prices. The runner maps the
deciles to the 9 V1 levels with the spec §4 rule.

The configuration was fixed before any run (spec §3): pinned checkpoint and
library, close only, log price, full expanding history, the authors'
benchmark settings except two documented deviations.

torch and timesfm are optional (`uv sync --group timesfm`). They are imported
only when the model is first used, so importing this module, the unit tests,
the Mac and CI never need them.
"""

import functools
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from typing import Any, Protocol

import numpy as np
import pandas as pd

from fintech_larper.models.base import Forecaster

CHECKPOINT = "google/timesfm-3.0-pytorch"
# Hugging Face commit of the checkpoint (2026-11-27); pinned so that the
# weights cannot change under a stored run.
REVISION = "297aa8f81ab7e152fa70c00de64e2da596d50572"
LIBRARY_VERSION = "3.0.2"
# The checkpoint's fixed quantile head (config.json "quantiles").
DECILES: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
MAX_CONTEXT = 15_360  # longer contexts are cut to the most recent points

# Inference settings, recorded with every run. Symmetric averaging and no
# z-normalisation follow the authors' benchmark evaluator; the two
# deviations are explained in spec §3.
SETTINGS: dict[str, Any] = {
    "use_symmetric_averaging": True,
    "use_znorm": False,
    "padding_mode": "none",
    # Deviation: log prices can be negative (NVDA's split-adjusted 2016
    # close is below $1), so clamping at 0 would be wrong.
    "make_positive": False,
    # Deviation: the runner sorts and counts crossings for every model.
    "sort_quantiles": False,
}


class Backend(Protocol):
    """What the forecaster needs from TimesFM: deciles of a 1-D series."""

    def forecast(self, context: np.ndarray, horizon: int) -> np.ndarray:
        """Return shape (horizon, len(DECILES)), in the units of `context`."""
        ...


INSTALL_HINT = "install the timesfm group: `uv sync --group timesfm`"


class TimesFM3Backend:
    """The real model: the pinned checkpoint on the GPU (or the CPU)."""

    def __init__(self, device: str | None = None) -> None:
        installed = _installed_version()
        if installed != LIBRARY_VERSION:
            raise RuntimeError(
                f"timesfm {LIBRARY_VERSION} is required, found {installed}; "
                + INSTALL_HINT
            )
        from timesfm3.torch import TimesFM3Forecaster

        self.model = TimesFM3Forecaster.from_pretrained(
            CHECKPOINT, device=device, revision=REVISION, per_core_batch_size=2
        )
        levels = tuple(self.model.config.quantiles)
        if levels != DECILES:
            raise RuntimeError(f"checkpoint quantiles {levels} != {DECILES}")

    def forecast(self, context: np.ndarray, horizon: int) -> np.ndarray:
        out = self.model.predict(
            context, horizon=horizon, return_quantiles=True, **SETTINGS
        )
        return out.quantiles


def _installed_version() -> str | None:
    try:
        return package_version("timesfm")
    except PackageNotFoundError:
        return None


@functools.cache
def _shared_backend() -> TimesFM3Backend:
    """Load the weights once per process; every stock reuses them."""
    return TimesFM3Backend()


def download_checkpoint() -> str:
    """Fetch the pinned checkpoint into the Hugging Face cache, so that the
    download is not part of a backtest's wall time. Returns its path."""
    from huggingface_hub import snapshot_download

    return snapshot_download(CHECKPOINT, revision=REVISION)


def accelerator() -> str:
    """GPU, CUDA and torch versions (or "CPU") for the run record."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(f"TimesFM-3 needs torch; {INSTALL_HINT}") from exc

    if torch.cuda.is_available():
        device = f"GPU {torch.cuda.get_device_name(0)} | CUDA {torch.version.cuda}"
    else:
        device = "CPU (no CUDA)"
    return f"{device} | torch {torch.__version__}"


class TimesFM3Forecaster(Forecaster):
    """TimesFM-3 zero-shot on the log close (V1 spec §3)."""

    name = "timesfm3"
    version = "1"
    refit_every = None  # frozen: `fit` only loads the weights
    native_levels = DECILES

    def __init__(self, backend: Backend | None = None) -> None:
        # A test passes a fake backend; otherwise the real one is loaded on
        # first use, so creating the object stays cheap and torch-free.
        self._backend = backend

    def config(self) -> dict[str, Any]:
        return {
            "library": "timesfm",
            "library_version": LIBRARY_VERSION,
            "checkpoint": CHECKPOINT,
            "revision": REVISION,
            "inputs": ["close"],
            "space": "log",
            "context": "full expanding history",
            "max_context": MAX_CONTEXT,
            "settings": dict(SETTINGS),
        }

    def hardware(self) -> str | None:
        return accelerator()

    def _model(self) -> Backend:
        if self._backend is None:
            self._backend = _shared_backend()
        return self._backend

    def fit(self, history: pd.DataFrame) -> None:
        """No training (zero-shot). Loads the weights, so the one-off load
        time is counted as the stock's single fit, not in a forecast."""
        self._model()

    def predict(self, history: pd.DataFrame, horizon: int) -> np.ndarray:
        log_close = np.log(history["close"].to_numpy(dtype=float))
        log_q = np.asarray(self._model().forecast(log_close, horizon), dtype=float)
        if log_q.shape != (horizon, len(DECILES)):
            raise ValueError(f"TimesFM returned shape {log_q.shape}")
        return np.exp(log_q)
