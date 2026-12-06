import numpy as np
import pandas as pd
import pytest

from fintech_larper.evaluation.bootstrap import (
    ALL_TICKERS,
    block_bootstrap_counts,
    metric_cube,
    relative_skill,
)
from fintech_larper.evaluation.metrics import ALL_HORIZONS

ORIGINS = pd.bdate_range("2024-01-01", periods=100)


def scored_frame(errors: dict[tuple[str, str], np.ndarray], horizons=(1, 2)):
    """Long scored rows; errors[(model, ticker)] has shape (len(ORIGINS),)
    and is reused for every horizon, scaled by the horizon."""
    rows = []
    for (model, ticker), values in errors.items():
        for h in horizons:
            rows.append(
                pd.DataFrame(
                    {
                        "model": model,
                        "ticker": ticker,
                        "origin_date": ORIGINS,
                        "horizon": h,
                        "abs_err": values * h,
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


# --- Block bootstrap ---------------------------------------------------------


def test_counts_draw_n_origins_per_replicate() -> None:
    counts = block_bootstrap_counts(103, block=20, reps=50, seed=1)
    assert counts.shape == (50, 103)
    assert (counts.sum(axis=1) == 103).all()


def test_counts_are_reproducible_and_seeded() -> None:
    a = block_bootstrap_counts(100, reps=10, seed=7)
    assert (a == block_bootstrap_counts(100, reps=10, seed=7)).all()
    assert not (a == block_bootstrap_counts(100, reps=10, seed=8)).all()


def test_one_block_covering_everything_is_the_original_sample() -> None:
    counts = block_bootstrap_counts(30, block=30, reps=5)
    assert (counts == 1).all()


def test_blocks_are_contiguous() -> None:
    # Two blocks of 20 consecutive origins per replicate.
    counts = block_bootstrap_counts(40, block=20, reps=200, seed=3)
    for row in counts:
        drawn = np.flatnonzero(row)
        # overlapping or adjacent blocks merge, so at most 2 runs
        runs = 1 + int((np.diff(drawn) > 1).sum())
        assert runs <= 2


def test_invalid_block_length() -> None:
    with pytest.raises(ValueError):
        block_bootstrap_counts(10, block=11)


# --- Relative skill ----------------------------------------------------------


@pytest.fixture
def base_errors() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {t: rng.gamma(2.0, 1.0, len(ORIGINS)) for t in ("A", "B")}


def skill(scored: pd.DataFrame, **kw) -> pd.DataFrame:
    return relative_skill(scored, "abs_err", reps=200, **kw).set_index(
        ["model", "ticker", "horizon"]
    )


def test_baseline_relative_to_itself_is_exactly_one(base_errors) -> None:
    scored = scored_frame({("naive", t): v for t, v in base_errors.items()})
    s = skill(scored)
    assert s.to_numpy() == pytest.approx(1.0)


def test_constant_ratio_is_exact_with_a_degenerate_interval(base_errors) -> None:
    errors = {("naive", t): v for t, v in base_errors.items()}
    errors |= {("better", t): 0.8 * v for t, v in base_errors.items()}
    s = skill(scored_frame(errors)).loc["better"]
    # Paired resampling: the same origins in numerator and denominator.
    assert s.to_numpy() == pytest.approx(0.8)


def test_all_stocks_is_the_geometric_mean(base_errors) -> None:
    errors = {("naive", t): v for t, v in base_errors.items()}
    errors[("m", "A")] = 2.0 * base_errors["A"]
    errors[("m", "B")] = 0.5 * base_errors["B"]
    s = skill(scored_frame(errors)).loc["m"]
    assert s.loc[("A", 1), "estimate"] == pytest.approx(2.0)
    assert s.loc[("B", 1), "estimate"] == pytest.approx(0.5)
    assert s.loc[(ALL_TICKERS, 1), "estimate"] == pytest.approx(1.0)


def test_noisy_model_gets_an_interval_around_its_estimate(base_errors) -> None:
    rng = np.random.default_rng(1)
    errors = {("naive", t): v for t, v in base_errors.items()}
    errors |= {
        ("m", t): v * rng.uniform(0.5, 1.3, len(ORIGINS))
        for t, v in base_errors.items()
    }
    s = skill(scored_frame(errors)).loc["m"]
    assert (s["lo"] < s["estimate"]).all() and (s["estimate"] < s["hi"]).all()
    assert (s["hi"] < 1).all()  # clearly better on average


def test_all_horizons_slice_averages_over_horizons() -> None:
    errors = {("naive", "A"): np.ones(len(ORIGINS))}
    cube, models, tickers, horizons, origins = metric_cube(
        scored_frame(errors, horizons=(1, 2, 3)), "abs_err"
    )
    assert horizons == [ALL_HORIZONS, 1, 2, 3]
    assert cube.shape == (1, 1, 4, len(ORIGINS))
    assert cube[0, 0, 0] == pytest.approx(2.0)  # mean of 1, 2, 3


def test_incomplete_grid_is_rejected(base_errors) -> None:
    errors = {("naive", t): v for t, v in base_errors.items()}
    errors |= {("m", t): v for t, v in base_errors.items()}
    scored = scored_frame(errors)
    scored = scored.drop(scored.index[-1])
    with pytest.raises(ValueError, match="incomplete forecast grid"):
        relative_skill(scored, "abs_err", reps=10)


def test_unknown_baseline(base_errors) -> None:
    scored = scored_frame({("m", t): v for t, v in base_errors.items()})
    with pytest.raises(ValueError, match="baseline"):
        relative_skill(scored, "abs_err", reps=10)
