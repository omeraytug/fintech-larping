from statistics import NormalDist

import numpy as np
import pytest

from fintech_larper.config import MEDIAN_INDEX, QUANTILES
from fintech_larper.models import MODELS, xgb
from fintech_larper.models.baselines import (
    ArimaForecaster,
    DriftForecaster,
    NaiveForecaster,
    VolScaledNaiveForecaster,
)
from tests.factories import stock_frame

H = 20


@pytest.fixture(scope="module")
def history():
    return stock_frame()


def test_registry() -> None:
    assert set(MODELS) == {
        "naive",
        "naive-vol60",
        "drift",
        "arima",
        "timesfm3",
        "kronos-base",
        "kronos-base-ft",
        "xgboost",
        "cc60-earn",
        "gk60-earn",
        "har-earn",
        "gjrt-earn",
        "xgboost-earn",
        "xgboost-earn-early",
        # Built from stored forecasts (COMBINATION_SPEC.md).
        "combo-3",
        "xgboost-aci",
        "cc60-earn-aci",
        "timesfm3-aci",
        "combo-3-aci",
    }


def test_naive_median_is_last_close_at_every_horizon(history) -> None:
    q = NaiveForecaster().predict(history, H)
    assert q[:, MEDIAN_INDEX] == pytest.approx(history["close"].iloc[-1])


def test_drift_median_is_linear_in_log_space(history) -> None:
    q = DriftForecaster().predict(history, H)
    log_median = np.log(q[:, MEDIAN_INDEX])
    steps = np.diff(log_median)
    assert steps == pytest.approx(np.full(H - 1, steps[0]))
    log_close = np.log(history["close"].to_numpy())
    mean_step = (log_close[-1] - log_close[0]) / (len(log_close) - 1)
    assert steps[0] == pytest.approx(mean_step)


@pytest.mark.parametrize(
    "cls",
    [NaiveForecaster, VolScaledNaiveForecaster, DriftForecaster, ArimaForecaster],
)
def test_quantiles_are_valid_and_widen_with_horizon(cls, history) -> None:
    model = cls()
    model.fit(history)
    q = model.predict(history, H)

    assert q.shape == (H, len(QUANTILES))
    assert np.isfinite(q).all() and (q > 0).all()
    assert (np.diff(q, axis=1) > 0).all()  # strictly increasing in tau
    width_95 = q[:, -1] - q[:, 0]
    assert width_95[-1] > width_95[0]


def test_arima_requires_fit(history) -> None:
    with pytest.raises(RuntimeError, match="before fit"):
        ArimaForecaster().predict(history, H)


def test_arima_forward_uses_new_history_without_refitting(history) -> None:
    model = ArimaForecaster()
    model.fit(history.iloc[:-10])
    params = model._model.model_["coef"].copy()
    q_old = model.predict(history.iloc[:-10], H)
    q_new = model.predict(history, H)
    assert model._model.model_["coef"] == params
    assert not np.allclose(q_old, q_new)


def test_vol_scaled_naive_keeps_the_naive_median(history) -> None:
    q = VolScaledNaiveForecaster().predict(history, H)
    assert (q[:, MEDIAN_INDEX] == history["close"].iloc[-1]).all()
    naive = NaiveForecaster().predict(history, H)
    assert q[:, MEDIAN_INDEX] == pytest.approx(naive[:, MEDIAN_INDEX], rel=1e-12)


def test_vol_scaled_naive_uses_xgboosts_sigma(history) -> None:
    """Every quantile is z_τ·σ_t·√h in log %, with σ_t exactly XGBoost's."""
    q = VolScaledNaiveForecaster().predict(history, H)
    assert VolScaledNaiveForecaster.window == xgb.SCALE_WINDOW
    sigma = xgb.scale(history)[-1]
    z = np.array([NormalDist().inv_cdf(t) for t in QUANTILES])
    steps = np.sqrt(np.arange(1, H + 1))[:, None]
    log_moves = 100 * np.log(q / history["close"].iloc[-1])
    assert log_moves == pytest.approx(z * sigma * steps, rel=1e-12, abs=1e-12)


def test_vol_scaled_naive_sees_only_the_last_61_sessions(history) -> None:
    model = VolScaledNaiveForecaster()
    q = model.predict(history, H)
    earlier = history.copy()
    earlier.iloc[:-61, :] *= 3.0
    assert np.array_equal(model.predict(earlier, H), q)
    later = history.copy()
    later.iloc[-61, history.columns.get_loc("close")] *= 1.05
    assert not np.allclose(model.predict(later, H), q)
    with pytest.raises(ValueError, match="needs 61 sessions"):
        model.predict(history.iloc[-60:], H)


def test_refit_schedules_follow_spec() -> None:
    assert NaiveForecaster.refit_every is None
    assert VolScaledNaiveForecaster.refit_every is None
    assert DriftForecaster.refit_every is None
    assert ArimaForecaster.refit_every == 20
