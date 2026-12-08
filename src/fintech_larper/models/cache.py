"""On-disk cache of trained models (Kronos fine-tuned, XGBoost).

A pooled model is fit once per refit date, but the runner calls `fit_pooled`
once per stock. The first call trains and stores the result under
`data/models/`; the others, and a resumed run, load it. A cache entry is a
directory holding the model files and a JSON record, written last, so its
presence marks a finished fit. The record holds the cache key (a hash of
everything the fit depends on) and each file's sha256.

Bump a model's `version` whenever its training code changes: the version is
part of the cache directory, so older fits are never loaded by newer code.
"""

import hashlib
import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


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


def spec_hash(spec: Mapping[str, Any]) -> str:
    """sha256 of a JSON-serializable description of a fit."""
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, data: Any) -> None:
    """Write atomically, so a crash never leaves a half-written record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


def check_cached(
    directory: Path,
    key: str,
    recorded_key: str,
    files: Iterable[tuple[str, str | None]],
) -> None:
    """Raise unless a cache entry matches `key` and every (file name,
    recorded sha256) pair matches the file on disk. Pass every file the
    model will load, with None for one its record does not list."""
    problem = None
    if recorded_key != key:
        problem = "its key differs from this fit's"
    else:
        for name, sha in files:
            path = directory / name
            if sha is None:
                problem = f"{name} is not in its record"
            elif not path.exists():
                problem = f"{name} is missing"
            elif file_sha256(path) != sha:
                problem = f"{name} does not match its recorded sha256"
            if problem:
                break
    if problem:
        raise RuntimeError(
            f"cached fit in {directory} is unusable: {problem}. "
            "Delete that directory to train again."
        )
