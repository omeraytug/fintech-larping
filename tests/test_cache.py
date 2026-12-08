import json

import numpy as np
import pandas as pd
import pytest

from fintech_larper.models.cache import (
    check_cached,
    data_hash,
    file_sha256,
    spec_hash,
    write_json,
)


def entry(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"weights")
    return [("a.bin", file_sha256(tmp_path / "a.bin"))]


def test_a_matching_entry_passes(tmp_path) -> None:
    check_cached(tmp_path, "k", "k", entry(tmp_path))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("key", "its key differs"),
        ("missing", "a.bin is missing"),
        ("altered", "a.bin does not match its recorded sha256"),
        ("unrecorded", "a.bin is not in its record"),
    ],
)
def test_an_unusable_entry_is_rejected(tmp_path, change, message) -> None:
    files = entry(tmp_path)
    recorded_key = "other" if change == "key" else "k"
    if change == "missing":
        (tmp_path / "a.bin").unlink()
    elif change == "altered":
        (tmp_path / "a.bin").write_bytes(b"tampered")
    elif change == "unrecorded":
        files = [("a.bin", None)]
    with pytest.raises(RuntimeError, match=f"{message}.*Delete that directory"):
        check_cached(tmp_path, "k", recorded_key, files)


def test_write_json_is_complete_and_leaves_no_temporary_file(tmp_path) -> None:
    path = tmp_path / "sub" / "training.json"
    write_json(path, {"key": "k", "files": {"a.bin": "0" * 64}})
    assert json.loads(path.read_text()) == {"key": "k", "files": {"a.bin": "0" * 64}}
    assert [p.name for p in path.parent.iterdir()] == ["training.json"]


def test_spec_hash_ignores_key_order() -> None:
    assert spec_hash({"a": 1, "b": [2, 3]}) == spec_hash({"b": [2, 3], "a": 1})
    assert spec_hash({"a": 1}) != spec_hash({"a": 2})


def test_data_hash_sees_tickers_dates_and_values() -> None:
    index = pd.date_range("2020-01-01", periods=3)
    frame = pd.DataFrame({"close": [1.0, 2.0, 3.0]}, index=index)
    base = data_hash({"A": frame})
    assert data_hash({"A": frame.copy()}) == base
    assert data_hash({"B": frame}) != base
    assert data_hash({"A": frame.set_axis(index + pd.Timedelta(days=1))}) != base
    changed = frame.copy()
    changed.iloc[1, 0] = np.nextafter(2.0, 3.0)
    assert data_hash({"A": changed}) != base
