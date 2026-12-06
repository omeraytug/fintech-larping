from statistics import NormalDist

import numpy as np
import pytest

from fintech_larper.config import QUANTILES
from fintech_larper.models.quantiles import map_levels, to_quantiles

DECILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
z = NormalDist().inv_cdf


def gaussian(levels, mu=0.3, sigma=2.0) -> np.ndarray:
    return np.array([mu + sigma * z(t) for t in levels])


def test_gaussian_quantiles_are_reproduced_exactly() -> None:
    out = map_levels(gaussian(DECILES), DECILES, QUANTILES)
    assert out == pytest.approx(gaussian(QUANTILES), abs=1e-12)


def test_native_levels_pass_through_unchanged() -> None:
    rng = np.random.default_rng(0)
    values = np.sort(rng.normal(size=(20, len(DECILES))), axis=1)
    out = map_levels(values, DECILES, QUANTILES)
    for tau in (0.1, 0.5, 0.9):
        assert np.array_equal(
            out[:, QUANTILES.index(tau)], values[:, DECILES.index(tau)]
        )


def test_identical_levels_are_the_identity() -> None:
    values = np.sort(np.random.default_rng(1).uniform(1, 2, (5, len(QUANTILES))))
    assert np.array_equal(to_quantiles(values, QUANTILES), values)


def test_output_is_monotone_for_any_sorted_input() -> None:
    rng = np.random.default_rng(2)
    values = np.sort(rng.standard_t(3, size=(500, len(DECILES))), axis=1)
    out = map_levels(values, DECILES, QUANTILES)
    assert (np.diff(out, axis=1) >= 0).all()


def test_each_tail_uses_its_own_outermost_segment() -> None:
    # A wider upper tail must stay wider: the lower tail ignores it.
    values = gaussian(DECILES, mu=0, sigma=1)
    values[-1] += 1.0  # stretch only the 0.8-0.9 segment
    out = map_levels(values, DECILES, QUANTILES)
    ref = map_levels(gaussian(DECILES, mu=0, sigma=1), DECILES, QUANTILES)
    assert out[:3] == pytest.approx(ref[:3])  # 0.025, 0.05, 0.1: unchanged
    slope = (values[-1] - values[-2]) / (z(0.9) - z(0.8))
    assert out[-1] == pytest.approx(values[-1] + slope * (z(0.975) - z(0.9)))


def test_interpolation_is_linear_in_normal_score() -> None:
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
    out = map_levels(values, DECILES, QUANTILES)
    w = (z(0.25) - z(0.2)) / (z(0.3) - z(0.2))
    assert out[QUANTILES.index(0.25)] == pytest.approx(2.0 + w)


def test_prices_stay_positive_in_the_tails() -> None:
    # Very wide deciles: extrapolated in log space, so still positive.
    prices = np.exp(gaussian(DECILES, mu=np.log(10), sigma=1.5))[None, :]
    out = to_quantiles(prices, DECILES)
    assert (out > 0).all() and out.shape == (1, len(QUANTILES))


@pytest.mark.parametrize(
    "levels", [(0.5,), (0.2, 0.1), (0.0, 0.5), (0.5, 1.0), (0.3, 0.3)]
)
def test_invalid_native_levels_raise(levels) -> None:
    with pytest.raises(ValueError):
        map_levels(np.zeros(len(levels)), levels, QUANTILES)


def test_wrong_number_of_values_raises() -> None:
    with pytest.raises(ValueError, match="levels"):
        map_levels(np.zeros(8), DECILES, QUANTILES)


def test_sample_quantiles_are_numpys_linear_quantiles() -> None:
    from fintech_larper.models.quantiles import sample_quantiles

    rng = np.random.default_rng(3)
    paths = 100 * np.exp(rng.normal(0, 0.02, (200, 20)).cumsum(axis=1))
    q = sample_quantiles(paths)
    assert q.shape == (20, len(QUANTILES))
    assert np.allclose(q, np.quantile(paths, QUANTILES, axis=0).T)
    assert (np.diff(q, axis=1) >= 0).all()
    with pytest.raises(ValueError):
        sample_quantiles(paths[:1])
