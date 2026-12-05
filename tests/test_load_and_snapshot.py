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
