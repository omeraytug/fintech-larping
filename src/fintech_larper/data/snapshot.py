"""Frozen data snapshots for reproducible experiments.

Yahoo can revise history, so experiments should record which data they ran
on. The content hash is computed from a canonical CSV rendering of the data
(not the Parquet bytes), so it is stable across Parquet library versions.
"""

import hashlib
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
from sqlalchemy import Engine

from fintech_larper.data.load import load_bars


@dataclass(frozen=True)
class SnapshotInfo:
    path: Path
    sha256: str
    rows: int


def content_hash(df: pd.DataFrame) -> str:
    canonical = df.sort_values(["ticker", "session_date"]).reset_index(drop=True)
    canonical = canonical[sorted(canonical.columns)]
    payload = canonical.to_csv(index=False, date_format="%Y-%m-%d").encode()
    return hashlib.sha256(payload).hexdigest()


def export_snapshot(
    engine: Engine, out_dir: Path, start: date, end: date
) -> SnapshotInfo:
    df = load_bars(engine, start=start, end=end)
    if df.empty:
        raise RuntimeError("No bars in the database for the requested range")

    digest = content_hash(df)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"bars_{start:%Y%m%d}_{end:%Y%m%d}.parquet"
    df.to_parquet(path, index=False)
    path.with_suffix(".sha256").write_text(f"{digest}  {path.name}\n")
    return SnapshotInfo(path=path, sha256=digest, rows=len(df))
