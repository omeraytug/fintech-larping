import pandas as pd
import pytest

from fintech_larper.data.load import load_bars
from fintech_larper.data.snapshot import content_hash
from tests.factories import bars


def test_load_bars_rejects_unknown_columns() -> None:
    with pytest.raises(ValueError, match="sentiment"):
        load_bars(engine=None, columns=["close", "sentiment"])  # type: ignore[arg-type]


def test_content_hash_ignores_row_and_column_order() -> None:
    df = bars()
    shuffled = df.sample(frac=1, random_state=1)[list(reversed(df.columns))]
    assert content_hash(df) == content_hash(shuffled)


def test_content_hash_detects_revised_values() -> None:
    df = bars()
    revised = df.copy()
    revised.loc[3, "close"] += 0.01
    assert content_hash(df) != content_hash(revised)


def test_load_snapshot_verifies_hash(tmp_path) -> None:
    from fintech_larper.data.snapshot import SnapshotMismatchError, load_snapshot

    df = bars()
    path = tmp_path / "snap.parquet"
    df.to_parquet(path, index=False)

    loaded = load_snapshot(path, content_hash(df))
    assert len(loaded) == len(df)
    with pytest.raises(SnapshotMismatchError):
        load_snapshot(path, "0" * 64)


def test_content_hash_keeps_time_of_day() -> None:
    times = pd.to_datetime(["2024-01-02 21:00", "2024-04-02 11:00"], utc=True)
    df = pd.DataFrame(
        {
            "ticker": "NVDA",
            "session_date": pd.to_datetime(["2024-01-03", "2024-04-02"]),
            "release_time": times,
        }
    )
    moved = df.assign(release_time=times + pd.Timedelta(hours=1))
    assert content_hash(df) != content_hash(moved)
    # The same instants in another timezone are the same data.
    local = df.assign(release_time=times.tz_convert("America/New_York"))
    assert content_hash(df) == content_hash(local)


def test_content_hash_orders_market_rows_by_symbol() -> None:
    df = bars().rename(columns={"ticker": "symbol"})
    shuffled = df.sample(frac=1, random_state=2)
    assert content_hash(df) == content_hash(shuffled)
