"""Frozen data snapshots for reproducible experiments.

Yahoo can revise history, so experiments should record which data they ran
on. The content hash is computed from a canonical CSV rendering of the data
(not the Parquet bytes), so it is stable across Parquet library versions.

Each dataset (`bars`, `market`, `earnings`) is its own file with its own
hash, so adding a dataset never changes an existing snapshot.
"""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
from sqlalchemy import Engine

from fintech_larper.data.load import (
    load_bars,
    load_earnings,
    load_market,
    load_pool_bars,
    load_pool_earnings,
)

# Row identity across datasets; whichever of these a frame has orders it.
SORT_KEYS = ("ticker", "symbol", "session_date")

LOADERS: dict[str, Callable[..., pd.DataFrame]] = {
    "bars": load_bars,
    "market": load_market,
    "earnings": load_earnings,
    # The pool of training stocks (docs/POOL_SPEC.md §2.3): files of their
    # own, so the three snapshots above never change.
    "pool_bars": load_pool_bars,
    "pool_earnings": load_pool_earnings,
}


@dataclass(frozen=True)
class SnapshotInfo:
    path: Path
    sha256: str
    rows: int
    written: bool  # False when an identical file was already there


def content_hash(df: pd.DataFrame) -> str:
    keys = [c for c in SORT_KEYS if c in df.columns]
    canonical = df.sort_values(keys).reset_index(drop=True)
    canonical = canonical[sorted(canonical.columns)]
    # Timezone-aware times (earnings release times) keep their time of day;
    # date_format below would cut them to the date.
    for column in canonical.columns:
        if isinstance(canonical[column].dtype, pd.DatetimeTZDtype):
            canonical[column] = (
                canonical[column].dt.tz_convert("UTC").map(pd.Timestamp.isoformat)
            )
    payload = canonical.to_csv(index=False, date_format="%Y-%m-%d").encode()
    return hashlib.sha256(payload).hexdigest()


class SnapshotMismatchError(RuntimeError):
    pass


def load_snapshot(path: Path, expected_sha256: str | None = None) -> pd.DataFrame:
    """Read a frozen snapshot; verify its content hash when one is expected.

    This is the read path for experiments (V1 spec §2): never the live DB.
    """
    df = pd.read_parquet(path)
    df["session_date"] = pd.to_datetime(df["session_date"])
    if expected_sha256 is not None:
        actual = content_hash(df)
        if actual != expected_sha256:
            raise SnapshotMismatchError(
                f"{path}: content hash {actual} does not match expected "
                f"{expected_sha256}. The data differs from the frozen snapshot."
            )
    return df


def export_snapshot(
    engine: Engine, out_dir: Path, start: date, end: date, dataset: str = "bars"
) -> SnapshotInfo:
    """Write `<dataset>_<start>_<end>.parquet` and its `.sha256`.

    A file that already exists is frozen: an identical export leaves it as it
    is, and one with different content (Yahoo revised the data) is refused.
    """
    df = LOADERS[dataset](engine, start=start, end=end)
    if df.empty:
        raise RuntimeError(f"No {dataset} rows in the database for the range")

    digest = content_hash(df)
    path = out_dir / f"{dataset}_{start:%Y%m%d}_{end:%Y%m%d}.parquet"
    sidecar = path.with_suffix(".sha256")
    written = not path.exists()
    if written:
        # Write then rename, so an interrupted export leaves no partial file.
        out_dir.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".parquet.partial")
        df.to_parquet(partial, index=False)
        partial.replace(path)
    else:
        frozen = content_hash(load_snapshot(path))
        if frozen != digest:
            raise SnapshotMismatchError(
                f"{path} exists with content hash {frozen}; the database now "
                f"gives {digest}. Frozen snapshots are never overwritten."
            )
    if not sidecar.exists():
        sidecar.write_text(f"{digest}  {path.name}\n")
    return SnapshotInfo(path=path, sha256=digest, rows=len(df), written=written)
