"""Kronos-base, zero-shot (V1 spec §3, §4, §7).

Kronos is a foundation model for candlestick (OHLCV) data. Its tokenizer
turns each z-scored bar into discrete tokens, and an autoregressive
transformer samples future bars token by token. Nothing is trained here.

At every origin the model gets the last `CONTEXT` bars up to the origin, as
raw OHLC prices (V1; V2 adds volume), plus the calendar dates of those bars
and of the next 20 sessions. It returns `N_SAMPLES` sampled close paths. The
runner turns them into the 9 V1 quantiles with the spec §4 sample rule and
stores the paths.

The configuration is fixed in spec §3 (amended once, see its changelog):
* Kronos-base, the largest released checkpoint;
* a 40-bar context, the daily lookback of the paper's forecasting
  evaluation. Longer daily contexts (256-512 bars) make Kronos pull prices
  toward the context mean, e.g. NVDA's 20-day median at half the last
  close, so the documented maximum of 512 is only a capacity limit. In our
  tests the pull acted in z-score space, so its price size grew with the
  context's price range: 40 bars shrink it but do not remove it (measured
  by spec §5.4);
* sampling from the model's own distribution: temperature 1, no top-k or
  top-p truncation (the paper's forecasting settings, T = 0.6 and top-p
  0.9, sharpen and truncate it and were tuned for a point metric).

The official predictor averages its samples into one path, so each sample
is drawn as its own batch row (`sample_count=1`) to keep the paths.

The model code is vendored unmodified (`vendor/kronos/`). It and its
dependencies (`uv sync --group kronos`) are imported only on first use, so
this module, the unit tests, the Mac and CI never need torch.
"""

import functools
import hashlib
import importlib
import sys
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from fintech_larper.calendar import next_sessions
from fintech_larper.models.base import Forecaster
from fintech_larper.models.gpu import accelerator, default_device, require_torch

GROUP = "kronos"
VENDOR_DIR = Path(__file__).parent / "vendor" / "kronos"
VENDOR_COMMIT = "67b630e67f6a18c9e9be918d9b4337c960db1e9a"
VENDORED_SHA256 = {
    "LICENSE": "acb2d194d378204e5f2be4dcd24d39ecac437903620c790c3315a96dab388fdc",
    "model/__init__.py": (
        "f8f856ca3fedadcaac97e196be23d1aeda1c3c9ffe8903d66d43ea3bcac6240c"
    ),
    "model/kronos.py": (
        "0a5f90282e2039c2de0771473419715c845def154896dbd0f5747837e6241032"
    ),
    "model/module.py": (
        "a07edbadc0e96804c8158c021bbc6063bb7cc43b34d7fc470d5c8ff2005a409f"
    ),
}

# Hugging Face commits, pinned so the weights cannot change under a run.
CHECKPOINT = "NeoQuasar/Kronos-base"
REVISION = "2b554741eca47781b64468546e77fef3e85130e6"
TOKENIZER = "NeoQuasar/Kronos-Tokenizer-base"
TOKENIZER_REVISION = "0e0117387f39004a9016484a186a908917e22426"

CONTEXT = 40  # bars per forecast: the paper's daily lookback (Table 8)
MAX_CONTEXT = 512  # the model's capacity limit, passed to the predictor
CLIP = 5.0  # the predictor's default clip of z-scored inputs
N_SAMPLES = 200  # sampled paths per origin (spec §3)
SAMPLING: dict[str, Any] = {"T": 1.0, "top_k": 0, "top_p": 1.0}


def check_vendored() -> None:
    """Fail if the vendored files differ from the pinned upstream commit."""
    for name, expected in VENDORED_SHA256.items():
        actual = hashlib.sha256((VENDOR_DIR / name).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"vendored Kronos file {name} was modified")


def import_vendored():
    """Import the vendored `model` package without side effects.

    Upstream imports itself as top-level `model` and appends "../" to
    sys.path; both are confined to this call."""
    require_torch(GROUP)
    check_vendored()
    expected = (VENDOR_DIR / "model").resolve()
    loaded = sys.modules.get("model")
    if loaded is not None and Path(loaded.__file__).resolve().parent != expected:
        raise RuntimeError(f"another top-level 'model' is imported: {loaded}")
    saved = list(sys.path)
    sys.path.insert(0, str(VENDOR_DIR))
    try:
        package = importlib.import_module("model")
    except ImportError as exc:
        raise RuntimeError(
            f"Kronos needs its dependencies: `uv sync --group {GROUP}`"
        ) from exc
    finally:
        sys.path[:] = saved
    if Path(package.__file__).resolve().parent != expected:
        raise RuntimeError(f"'model' resolved to {package.__file__}")
    return package


class Backend(Protocol):
    def sample(
        self,
        context: pd.DataFrame,
        horizon_dates: pd.DatetimeIndex,
        n: int,
        seed: int,
    ) -> np.ndarray:
        """`n` sampled close paths, shape (n, len(horizon_dates)), given the
        bars in `context` (indexed by session date)."""
        ...


class KronosBackend:
    """The real model: pinned tokenizer and weights, official predictor."""

    def __init__(self, device: str) -> None:
        package = import_vendored()
        tokenizer = package.KronosTokenizer.from_pretrained(
            TOKENIZER, revision=TOKENIZER_REVISION
        )
        model = package.Kronos.from_pretrained(CHECKPOINT, revision=REVISION)
        tokenizer.eval()
        model.eval()  # no dropout at inference
        self.predictor = package.KronosPredictor(
            model, tokenizer, device=device, max_context=MAX_CONTEXT, clip=CLIP
        )
        self.torch = require_torch(GROUP)

    def sample(self, context, horizon_dates, n, seed) -> np.ndarray:
        x_dates = pd.Series(context.index)
        y_dates = pd.Series(horizon_dates)
        self.torch.manual_seed(seed)  # all devices
        out = self.predictor.predict_batch(
            [context] * n,
            [x_dates] * n,
            [y_dates] * n,
            pred_len=len(horizon_dates),
            sample_count=1,
            verbose=False,
            **SAMPLING,
        )
        return np.stack([frame["close"].to_numpy() for frame in out])


@functools.cache
def _shared_backend(device: str) -> KronosBackend:
    """Load the weights once per process and device; every stock reuses them."""
    return KronosBackend(device)


def download_checkpoints() -> list[str]:
    """Fetch the pinned tokenizer and weights into the Hugging Face cache,
    so downloads are not part of a backtest's wall time."""
    from huggingface_hub import snapshot_download

    return [
        snapshot_download(TOKENIZER, revision=TOKENIZER_REVISION),
        snapshot_download(CHECKPOINT, revision=REVISION),
    ]


def context_seed(context: pd.DataFrame) -> int:
    """A seed derived from the context itself: the same inputs always give the
    same paths (also after a resumed run), and each stock and origin gets its
    own random numbers without the model knowing the ticker."""
    digest = hashlib.sha256()
    digest.update(context.index.asi8.tobytes())
    digest.update(np.ascontiguousarray(context.to_numpy(dtype=float)).tobytes())
    return int.from_bytes(digest.digest()[:8], "little") & (2**63 - 1)


class KronosForecaster(Forecaster):
    """Kronos-base zero-shot on OHLC bars (V1 spec §3)."""

    name = "kronos-base"
    version = "1"
    refit_every = None  # frozen: `fit` only loads the weights
    output = "samples"

    def __init__(self, backend: Backend | None = None, device: str | None = None):
        self._backend = backend
        self._device = device

    def config(self) -> dict[str, Any]:
        return {
            "code": f"github.com/shiyu-coder/Kronos@{VENDOR_COMMIT}",
            "checkpoint": CHECKPOINT,
            "revision": REVISION,
            "tokenizer": TOKENIZER,
            "tokenizer_revision": TOKENIZER_REVISION,
            "inputs": "all columns of the input version (V1: open/high/low/close)",
            "space": "price (z-scored per context by the predictor)",
            "context": CONTEXT,
            "max_context": MAX_CONTEXT,
            "clip": CLIP,
            "n_samples": N_SAMPLES,
            "sampling": dict(SAMPLING),
            "future_dates": "XNYS calendar",
            "seed": "sha256 of the context",
        }

    def hardware(self) -> str | None:
        return accelerator(GROUP)

    def _model(self) -> Backend:
        if self._backend is None:
            self._backend = _shared_backend(self._device or default_device(GROUP))
        return self._backend

    def fit(self, history: pd.DataFrame) -> None:
        """No training (zero-shot); loads the weights once."""
        self._model()

    def predict(self, history: pd.DataFrame, horizon: int) -> np.ndarray:
        context = history.iloc[-CONTEXT:]
        dates = next_sessions(context.index[-1], horizon)
        paths = self._model().sample(context, dates, N_SAMPLES, context_seed(context))
        paths = np.asarray(paths, dtype=float)
        if paths.shape != (N_SAMPLES, horizon):
            raise ValueError(f"Kronos returned paths of shape {paths.shape}")
        return paths
