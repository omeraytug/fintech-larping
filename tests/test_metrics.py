import numpy as np
import pandas as pd
import pytest

from fintech_larper.config import QUANTILES
from fintech_larper.evaluation.metrics import (
    ALL_HORIZONS,
    QUANTILE_COLUMNS,
    crps_from_quantiles,
    inside,
    pinball,
    score,
    summarize,
    to_log_space,
    winkler,
)

# --- Elementary metrics, hand-computed ---------------------------------------


def test_log_space_is_percent_log_ratio() -> None:
    assert to_log_space(np.array([100.0]), 100.0) == pytest.approx([0.0])
    assert to_log_space(np.array([110.0]), 100.0) == pytest.approx([100 * np.log(1.1)])
    q = to_log_space(np.array([[100.0, 200.0], [50.0, 50.0]]), np.array([100.0, 50.0]))
    assert q == pytest.approx(np.array([[0.0, 100 * np.log(2)], [0.0, 0.0]]))


def test_pinball_by_hand() -> None:
    taus = np.array([0.1, 0.5, 0.9])
    q = np.array([[-1.0, 0.0, 1.0]])
    # z = 2 is above every quantile: loss = τ · (z − q)
    assert pinball(np.array([2.0]), q, taus) == pytest.approx(
        np.array([[0.3, 1.0, 0.9]])
    )
    # z = -2 is below every quantile: loss = (1 − τ) · (q − z)
    assert pinball(np.array([-2.0]), q, taus) == pytest.approx(
        np.array([[0.9, 1.0, 0.3]])
    )


def test_crps_is_twice_mean_pinball() -> None:
    taus = np.array([0.1, 0.5, 0.9])
    q = np.array([[-1.0, 0.0, 1.0]])
    assert crps_from_quantiles(np.array([2.0]), q, taus) == pytest.approx(
        [2 * (0.3 + 1.0 + 0.9) / 3]
    )


def test_crps_of_a_perfect_point_mass_is_zero() -> None:
    q = np.full((1, len(QUANTILES)), 3.0)
    assert crps_from_quantiles(np.array([3.0]), q) == pytest.approx([0.0])


def test_inside_includes_bounds() -> None:
    z = np.array([-1.0, 0.0, 1.0, 1.5])
    assert inside(z, np.zeros(4), np.ones(4)).tolist() == [0, 1, 1, 0]


def test_winkler_by_hand() -> None:
    lo, hi, alpha = np.array([-1.0]), np.array([1.0]), 0.2
    assert winkler(np.array([0.0]), lo, hi, alpha) == pytest.approx([2.0])
    # 0.5 below the lower bound: width + (2/0.2) · 0.5
    assert winkler(np.array([-1.5]), lo, hi, alpha) == pytest.approx([7.0])
    assert winkler(np.array([3.0]), lo, hi, alpha) == pytest.approx([22.0])


# --- score / summarize -------------------------------------------------------


def forecast_rows(actual: float, point: float, spread: float) -> dict:
    """A forecast with origin close 100 and log-symmetric quantiles."""
    z = np.array([-1.96, -1.645, -1.2816, -0.6745, 0, 0.6745, 1.2816, 1.645, 1.96])
    q = point * np.exp(z * spread)
    return {
        "point": point,
        "origin_close": 100.0,
        "actual": actual,
        **dict(zip(QUANTILE_COLUMNS, q, strict=True)),
    }


def frame(rows: list[dict], horizons: list[int]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df.insert(0, "model", "m")
    df.insert(1, "ticker", "T")
    df.insert(2, "origin_date", pd.Timestamp("2024-01-02"))
    df.insert(3, "horizon", horizons)
    df.insert(4, "target_date", pd.Timestamp("2024-01-03"))
    return df


def test_score_point_errors() -> None:
    df = frame([forecast_rows(actual=100.0, point=110.0, spread=0.05)], [1])
    s = score(df).iloc[0]
    assert s["err"] == pytest.approx(100 * np.log(1.1))  # over-forecast > 0
    assert s["abs_err"] == pytest.approx(100 * np.log(1.1))
    assert s["abs_err_usd"] == pytest.approx(10.0)
    assert s["sq_err_usd"] == pytest.approx(100.0)


def test_score_interval_metrics() -> None:
    # Actual far above every quantile.
    df = frame([forecast_rows(actual=200.0, point=100.0, spread=0.01)], [1])
    s = score(df).iloc[0]
    for level in (50, 80, 90, 95):
        assert s[f"cover_{level}"] == 0.0
    assert (s["below_lo95"], s["above_hi95"]) == (0.0, 1.0)
    assert s[[c for c in s.index if c.startswith("le_q")]].sum() == 0
    z, hi = 100 * np.log(2.0), 100 * 1.2816 * 0.01
    assert s["width_80"] == pytest.approx(2 * hi)
    assert s["winkler_80"] == pytest.approx(2 * hi + (2 / 0.2) * (z - hi))


def test_score_actual_at_the_median() -> None:
    df = frame([forecast_rows(actual=100.0, point=100.0, spread=0.02)], [1])
    s = score(df).iloc[0]
    assert s["err"] == pytest.approx(0.0)
    assert s["cover_50"] == 1.0
    assert s["le_q0.5"] == 1.0 and s["le_q0.25"] == 0.0


def test_score_is_scale_free() -> None:
    small = frame([forecast_rows(actual=104.0, point=101.0, spread=0.03)], [1])
    big = small.copy()
    big[["point", "origin_close", "actual", *QUANTILE_COLUMNS]] *= 1000
    cols = ["err", "crps", "width_95", "winkler_95"]
    assert score(big)[cols].to_numpy() == pytest.approx(score(small)[cols].to_numpy())


def test_summarize_adds_all_horizon_rows_and_rmse() -> None:
    df = frame(
        [
            forecast_rows(actual=100.0, point=100.0 * np.exp(0.01), spread=0.02),
            forecast_rows(actual=100.0, point=100.0 * np.exp(-0.03), spread=0.02),
        ],
        [1, 2],
    )
    summary = summarize(score(df))
    assert list(summary.index.get_level_values("horizon")) == [ALL_HORIZONS, 1, 2]
    pooled = summary.loc[("m", "T", ALL_HORIZONS)]
    assert pooled["mae"] == pytest.approx(2.0)
    assert pooled["bias"] == pytest.approx(-1.0)
    assert pooled["rmse"] == pytest.approx(np.sqrt((1 + 9) / 2))
    assert summary.loc[("m", "T", 2), "rmse"] == pytest.approx(3.0)
