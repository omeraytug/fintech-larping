"""Online recalibration with DtACI (COMBINATION_SPEC §3.2)."""

from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from fintech_larper.config import MEDIAN_INDEX, QUANTILES
from fintech_larper.evaluation.metrics import QUANTILE_COLUMNS
from fintech_larper.models import MODELS
from fintech_larper.models.baselines import VolScaledNaiveForecaster
from fintech_larper.models.combination import Combo3
from fintech_larper.models.quantiles import map_levels
from fintech_larper.models.recalibration import (
    ACI_GAMMA,
    ADJUSTED,
    DtACI,
    OnlineRecalibration,
    covered,
    dtaci_eta,
    pit,
    quantile_at,
    reported_levels,
)
from fintech_larper.models.stored import StoredForecasts
from fintech_larper.models.timesfm import TimesFM3Forecaster
from fintech_larper.models.vol_baselines import CloseVolEarningsForecaster
from fintech_larper.models.xgb import XGBoostForecaster
from tests.derived_helpers import (
    frame,
    origins_of,
    quantiles,
    run_derived,
    stored_forecasts,
)

Z = np.array([NormalDist().inv_cdf(q) for q in QUANTILES])


class Vol60ACI(OnlineRecalibration):
    name = "test-aci"
    source = VolScaledNaiveForecaster


@pytest.fixture(scope="module")
def history() -> pd.DataFrame:
    return frame()


@pytest.fixture(scope="module")
def stored(history) -> pd.DataFrame:
    return stored_forecasts(history, [VolScaledNaiveForecaster])


@pytest.fixture(scope="module")
def recalibrated(history, stored):
    return run_derived(Vol60ACI, history, stored)


def by_key(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["origin_date", "horizon"]).reset_index(drop=True)


# --- The quantile function -------------------------------------------------------


def test_quantile_at_follows_the_spec_mapping_rule() -> None:
    rng = np.random.default_rng(0)
    log_q = np.sort(rng.normal(0, 1, (6, 9)), axis=1)
    native = quantile_at(log_q, np.broadcast_to(QUANTILES, (6, 9)))
    np.testing.assert_array_equal(native, log_q)  # stored levels: exact
    others = (0.001, 0.01, 0.3, 0.6, 0.97, 0.999)
    got = quantile_at(log_q, np.broadcast_to(others, (6, len(others))))
    np.testing.assert_allclose(got, map_levels(log_q, QUANTILES, others))


def test_pit_inverts_the_quantile_function() -> None:
    rng = np.random.default_rng(1)
    log_q = np.sort(rng.normal(0, 1, (500, 9)), axis=1)
    y = rng.normal(0, 1.5, 500)  # also beyond the outermost levels
    u = pit(log_q, y)
    assert ((u >= 0) & (u <= 1)).all()
    assert ((u < QUANTILES[0]) | (u > QUANTILES[-1])).any()
    inner = (u > 1e-9) & (u < 1 - 1e-9)  # beyond, Φ⁻¹ loses precision
    assert inner.mean() > 0.95
    back = quantile_at(log_q[inner], u[inner, None])[:, 0]
    np.testing.assert_allclose(back, y[inner], atol=1e-6)
    # Gaussian quantiles: the PIT is the normal CDF.
    gauss = 0.5 + 2 * Z
    assert pit(gauss, np.array(1.5)) == pytest.approx(NormalDist(0.5, 2).cdf(1.5))


def test_pit_with_flat_outer_segments() -> None:
    flat = np.array([0, 0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.6])
    assert pit(flat, np.array(-1.0)) == 0
    assert pit(flat, np.array(1.0)) == 1


# --- DtACI ------------------------------------------------------------------------


def test_eta_is_the_papers_fixed_choice() -> None:
    # The authors' code passes eta = 2.72 for alpha = 0.1, k = 8, |I| = 500.
    assert dtaci_eta(0.1) == pytest.approx(2.72, abs=0.05)
    assert dtaci_eta(0.025) == pytest.approx(dtaci_eta(0.975))


def test_one_expert_is_plain_aci() -> None:
    tau, gamma = 0.9, 0.05
    dt = DtACI((tau,), gammas=(gamma,))
    level = tau
    rng = np.random.default_rng(2)
    for u in rng.uniform(size=200):
        issued = dt.levels.copy()
        dt.update((), issued, u)
        # Gibbs & Candès (2021), eq. 2, on the level scale.
        level += gamma * (tau - (level >= u))
        assert dt.level()[0] == pytest.approx(level)


def test_expert_weights_follow_algorithm_2() -> None:
    tau, gammas, sigma, eta = 0.8, (0.01, 0.1), 0.001, 3.0
    dt = DtACI((tau,), gammas=gammas, sigma=sigma, etas=(eta,))
    u = 0.95  # not covered by either expert, both at 0.8
    dt.update((), dt.levels.copy(), u)
    loss = tau * (u - tau)  # the same for both experts
    w = np.full(2, 0.5) * np.exp(-eta * loss)
    expected = (1 - sigma) * w / w.sum() + sigma / 2
    np.testing.assert_allclose(dt.weights[0], expected)
    np.testing.assert_allclose(dt.levels[0], tau + np.array(gammas) * tau)

    # Now the experts differ: the one closer to u loses less and gains weight.
    dt.update((), dt.levels.copy(), 0.805)
    assert dt.weights[0, 0] > dt.weights[0, 1]


def online_run(dt: DtACI, u: np.ndarray) -> np.ndarray:
    """Feed PIT values `u` one at a time, each outcome known before the next
    forecast; returns whether each reported level covered its outcome."""
    cover = []
    for value in u:
        cover.append(bool(covered(dt.level()[0], value)))
        dt.update((), dt.levels.copy(), value)
    return np.array(cover)


def test_aci_keeps_long_run_coverage_whatever_the_outcomes() -> None:
    """Gibbs & Candès (2021), Lemma 4.1 and Prop. 4.1: the level stays in
    [−γ, 1 + γ] and the coverage misses τ by at most
    (max(τ, 1 − τ) + γ) / (γT). Checked on an adversarial sequence."""
    tau, gamma, T = 0.9, 0.05, 5000
    dt = DtACI((tau,), gammas=(gamma,))
    cover = []
    for _ in range(T):
        level = dt.levels.copy()
        u = 0.99 if level[0, 0] < 0.97 else 0.0  # miss whenever possible
        cover.append(bool(covered(level, u)[0, 0]))
        dt.update((), level, u)
        assert -gamma <= dt.levels[0, 0] <= 1 + gamma
    bound = (max(tau, 1 - tau) + gamma) / (gamma * T)
    assert abs(np.mean(cover) - tau) <= bound


def test_dtaci_corrects_a_miscalibrated_level() -> None:
    """Outcomes with too much PIT mass above 0.9: the nominal level 0.9
    covers 80%; DtACI moves its coverage to about 90%."""
    rng = np.random.default_rng(3)
    T = 4000
    u = np.where(
        rng.uniform(size=T) < 0.8,
        rng.uniform(0, 0.9, T),
        rng.uniform(0.9, 0.9999, T),
    )
    assert covered(np.full(T, 0.9), u).mean() == pytest.approx(0.8, abs=0.02)
    cover = online_run(DtACI((0.9,)), u)
    assert cover[T // 2 :].mean() == pytest.approx(0.9, abs=0.015)


def test_reported_levels_keep_the_median_and_the_sides() -> None:
    adjusted = np.array([[-0.2, 0.06, 0.6, 0.2, 0.4, 0.9, 0.95, 1.4]])
    levels = reported_levels(adjusted)
    assert levels.shape == (1, 9)
    assert levels[0, MEDIAN_INDEX] == 0.5
    np.testing.assert_allclose(
        levels[0], [0.001, 0.06, 0.5, 0.2, 0.5, 0.5, 0.9, 0.95, 0.999]
    )


# --- The model in the walk-forward ------------------------------------------------


def test_registered_models_and_their_sources() -> None:
    expected = {
        "xgboost-aci": XGBoostForecaster,
        "cc60-earn-aci": CloseVolEarningsForecaster,
        "timesfm3-aci": TimesFM3Forecaster,
        "combo-3-aci": Combo3,
    }
    for name, source in expected.items():
        assert MODELS[name].sources == (source,)
    assert MODELS["xgboost-aci"]().config()["gamma"] == ACI_GAMMA == 0.005
    assert len(ADJUSTED) == 8 and 0.5 not in ADJUSTED


def test_the_median_is_the_sources(recalibrated, stored) -> None:
    df, _ = recalibrated
    src = by_key(stored)
    got = by_key(df)
    np.testing.assert_array_equal(got["point"], src["q0.5"])
    np.testing.assert_array_equal(quantiles(got)[:, MEDIAN_INDEX], src["q0.5"])


def test_nothing_changes_before_the_first_outcome_is_known(
    recalibrated, stored, history
) -> None:
    """Horizon h's first outcome is known h sessions after the first origin,
    so its first h origins report the source's quantiles."""
    df, _ = recalibrated
    origins = origins_of(history)
    got, src = by_key(df), by_key(stored)
    position = origins.get_indexer(got["origin_date"])
    early = position < got["horizon"].to_numpy()
    np.testing.assert_allclose(
        quantiles(got[early]), src.loc[early, QUANTILE_COLUMNS], rtol=1e-12
    )
    assert not np.allclose(quantiles(got[~early]), src.loc[~early, QUANTILE_COLUMNS])


def test_each_horizon_runs_one_aci_per_chain(history, stored) -> None:
    """Horizon h splits the origins into h chains h sessions apart; each
    chain is plain ACI (γ = 0.005) with every outcome known at its next
    origin: λ ← λ + γ(τ − 1{λ ≥ u}), starting at τ."""
    model = Vol60ACI()
    model.use_stored(stored)
    origins = origins_of(history)
    model.predict(history.loc[: origins[-1]], 20)

    src = StoredForecasts(stored, "naive-vol60")
    log_close = np.log(history["close"])
    for h in (1, 3, 20):
        for chain in range(h):
            level = np.asarray(ADJUSTED, dtype=float)
            for s in range(chain, len(origins), h):
                np.testing.assert_allclose(model._levels[s, h - 1], level, rtol=1e-12)
                target = pd.Timestamp(src.targets[s, h - 1])
                u = pit(src.log_q[s, h - 1], log_close[target])
                level = level + ACI_GAMMA * (np.asarray(ADJUSTED) - (level >= u))


def test_no_close_or_forecast_after_the_origin_is_used(history, stored) -> None:
    origins = origins_of(history)
    cut = origins[60]
    moved = history.copy()
    moved.loc[moved.index > cut, ["open", "high", "low", "close"]] *= 1.5
    changed = stored.copy()
    changed.loc[changed["origin_date"] > cut, QUANTILE_COLUMNS] *= 1.3

    before, _ = run_derived(Vol60ACI, history, stored)
    after, _ = run_derived(Vol60ACI, moved, changed)
    upto = before["origin_date"] <= cut
    np.testing.assert_array_equal(quantiles(before[upto]), quantiles(after[upto]))


def test_an_outcome_is_used_from_its_target_session_on(history, stored) -> None:
    """Positive control: the close at the origin is the outcome of the
    previous origin's h1 forecast, so changing it changes the h1 forecast
    at the origin but nothing earlier."""
    origins = origins_of(history)
    cut = origins[60]
    moved = history.copy()
    moved.loc[cut, "close"] *= 1.2

    before, _ = run_derived(Vol60ACI, history, stored)
    after, _ = run_derived(Vol60ACI, moved, stored)
    earlier = before["origin_date"] < cut
    np.testing.assert_array_equal(quantiles(before[earlier]), quantiles(after[earlier]))
    at_h1 = (before["origin_date"] == cut) & (before["horizon"] == 1)
    assert not np.allclose(quantiles(before[at_h1]), quantiles(after[at_h1]))


def test_a_resumed_run_gives_the_same_forecasts(history, stored, recalibrated) -> None:
    full, _ = recalibrated
    origins = origins_of(history)
    skip = frozenset(origins[:70])
    resumed, _ = run_derived(Vol60ACI, history, stored, skip=skip)
    rest = by_key(full[~full["origin_date"].isin(skip)])
    np.testing.assert_array_equal(quantiles(by_key(resumed)), quantiles(rest))


def test_origins_must_come_in_order(history, stored) -> None:
    model = Vol60ACI()
    model.use_stored(stored)
    origins = origins_of(history)
    model.predict(history.loc[: origins[10]], 20)
    with pytest.raises(ValueError, match="in order"):
        model.predict(history.loc[: origins[5]], 20)
    with pytest.raises(ValueError, match="no stored naive-vol60 forecast"):
        model.predict(history.loc[: origins[0] - pd.Timedelta(days=1)], 20)
