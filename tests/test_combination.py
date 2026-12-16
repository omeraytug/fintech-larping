"""Equal-weight quantile averaging of stored forecasts (COMBINATION_SPEC §3.1)."""

import numpy as np
import pandas as pd
import pytest

from fintech_larper.config import MEDIAN_INDEX
from fintech_larper.evaluation.metrics import QUANTILE_COLUMNS
from fintech_larper.evaluation.runner import forecasts_sha256, source_provenance
from fintech_larper.models import MODELS
from fintech_larper.models.baselines import (
    DriftForecaster,
    NaiveForecaster,
    VolScaledNaiveForecaster,
)
from fintech_larper.models.combination import Combo3, QuantileAverage
from fintech_larper.models.stored import StoredForecasts
from tests.derived_helpers import (
    frame,
    origins_of,
    quantiles,
    run_derived,
    stored_forecasts,
)

MEMBERS = (NaiveForecaster, VolScaledNaiveForecaster, DriftForecaster)


class ThreeBaselines(QuantileAverage):
    name = "test-combo"
    sources = MEMBERS


@pytest.fixture(scope="module")
def history() -> pd.DataFrame:
    return frame(end=pd.Timestamp("2024-08-30").date())


@pytest.fixture(scope="module")
def stored(history) -> pd.DataFrame:
    return stored_forecasts(history, MEMBERS)


def test_combo3_members_and_weights_are_the_pre_registered_ones() -> None:
    assert [s.name for s in Combo3.sources] == ["xgboost", "timesfm3", "naive-vol60"]
    config = Combo3().config()
    assert config["weights"] == pytest.approx([1 / 3] * 3)
    assert MODELS["combo-3"] is Combo3


def test_combination_is_the_geometric_mean_of_the_members(history, stored) -> None:
    df, stats = run_derived(ThreeBaselines, history, stored)

    keys = ["origin_date", "horizon"]
    logs = [
        np.log(
            stored[stored["model"] == m.name]
            .sort_values(keys)[QUANTILE_COLUMNS]
            .to_numpy()
        )
        for m in MEMBERS
    ]
    expected = np.exp(np.mean(logs, axis=0))
    got = quantiles(df.sort_values(keys))
    np.testing.assert_allclose(got, expected, rtol=1e-12)
    # The members are sorted, so their average is: nothing crosses.
    assert stats.crossed_quantiles == 0
    assert (np.diff(got, axis=1) >= 0).all()
    np.testing.assert_allclose(df["point"], quantiles(df)[:, MEDIAN_INDEX])
    assert len(df) == len(origins_of(history)) * 20


def test_a_missing_member_forecast_stops_the_run(history, stored) -> None:
    origin = origins_of(history)[10]
    drift = (stored["model"] == "drift") & (stored["origin_date"] == origin)
    with pytest.raises(ValueError, match="no stored drift forecast"):
        run_derived(ThreeBaselines, history, stored[~drift])


def test_stored_forecasts_need_every_horizon(stored) -> None:
    rows = stored[stored["model"] == "naive"]
    with pytest.raises(ValueError, match="horizons 1..20"):
        StoredForecasts(rows[rows["horizon"] != 7], "naive")
    with pytest.raises(ValueError, match="no stored drift"):
        StoredForecasts(rows, "drift")


def test_combination_reads_no_member_row_after_the_origin(history, stored) -> None:
    origins = origins_of(history)
    cut = origins[40]
    later = stored["origin_date"] > cut
    changed = stored.copy()
    changed.loc[later, QUANTILE_COLUMNS] *= 1.3

    before, _ = run_derived(ThreeBaselines, history, stored)
    after, _ = run_derived(ThreeBaselines, history, changed)
    upto = before["origin_date"] <= cut
    np.testing.assert_array_equal(quantiles(before[upto]), quantiles(after[upto]))
    assert not np.allclose(quantiles(before[~upto]), quantiles(after[~upto]))


# --- The run record of a model built from stored forecasts ---------------------


def runs_for(*names: str, snapshot: str = "sha") -> dict[str, list[dict]]:
    return {
        name: [
            {
                "id": i + 1,
                "status": "succeeded",
                "git_sha": "abc",
                "snapshot_sha256": snapshot,
                "forecasts_written": 100,
            }
        ]
        for i, name in enumerate(names)
    }


def test_provenance_names_the_source_runs_and_hashes_what_was_read(stored) -> None:
    provenance = source_provenance(
        ThreeBaselines(), runs_for("naive", "naive-vol60", "drift"), stored, "sha"
    )
    assert list(provenance) == ["naive", "naive-vol60", "drift"]
    naive = provenance["naive"]
    assert naive["backtest_runs"] == [
        {"id": 1, "status": "succeeded", "git_sha": "abc", "forecasts_written": 100}
    ]
    assert naive["forecasts_read"] == (stored["model"] == "naive").sum()
    rows = stored[stored["model"] == "naive"]
    assert naive["forecasts_sha256"] == forecasts_sha256(
        rows.sample(frac=1, random_state=0)
    )
    changed = rows.copy()
    changed.loc[changed.index[0], "q0.5"] *= 1.0001
    assert forecasts_sha256(changed) != naive["forecasts_sha256"]


def test_provenance_refuses_missing_or_mismatched_sources(stored) -> None:
    with pytest.raises(ValueError, match="drift, which has no backtest run"):
        source_provenance(
            ThreeBaselines(), runs_for("naive", "naive-vol60"), stored, "sha"
        )
    with pytest.raises(ValueError, match="was run on snapshot"):
        source_provenance(
            ThreeBaselines(),
            runs_for("naive", "naive-vol60", "drift", snapshot="other"),
            stored,
            "sha",
        )
