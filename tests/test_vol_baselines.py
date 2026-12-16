"""Volatility baselines with an earnings jump (docs/VOL_BASELINES_SPEC.md)."""

import math
from datetime import date

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr

from fintech_larper.config import MEDIAN_INDEX, QUANTILES
from fintech_larper.evaluation.runner import generate_forecasts
from fintech_larper.evaluation.walk_forward import forecast_origins
from fintech_larper.models import MODELS
from fintech_larper.models import vol_baselines as vb
from fintech_larper.models.baselines import VolScaledNaiveForecaster
from tests.factories import stock_frame

H = 20
NAMES = ("cc60-earn", "gk60-earn", "har-earn", "gjrt-earn")
G = 2 * math.log(2) - 1


@pytest.fixture(scope="module")
def history() -> pd.DataFrame:
    """Five years of a V3 stock: about 20 earnings sessions."""
    return stock_frame(date(2017, 1, 3), date(2021, 12, 31), input_version="V3")


def fitted(name: str, history: pd.DataFrame):
    model = MODELS[name]()
    model.fit(history)
    return model


# --- Estimators against hand-computed values --------------------------------


@pytest.fixture
def two_sessions() -> vb.DailyTerms:
    """Three rows whose log prices ×100 are whole numbers. Session 1:
    gap 1, ln H/O 2, ln L/O −2, ln C/O 1 (return 2). Session 2: gap −1,
    ln H/O 3, ln L/O −1, ln C/O 2 (return 1)."""
    log = pd.DataFrame(
        {
            "open": [0.0, 1.0, 1.0],
            "high": [0.0, 3.0, 4.0],
            "low": [0.0, -1.0, 0.0],
            "close": [0.0, 2.0, 3.0],
        }
    )
    frame = np.exp(log / 100).assign(earn_since=[5, 6, 7])
    return vb.daily_terms(frame)


def test_daily_terms(two_sessions) -> None:
    t = two_sessions
    for got, want in (
        (t.r, [2, 1]),
        (t.o, [1, -1]),
        (t.u, [2, 3]),
        (t.d, [-2, -1]),
        (t.c, [1, 2]),
    ):
        assert got == pytest.approx(want, abs=1e-12)
    assert not t.earn.any()


def test_close_variance_by_hand(two_sessions) -> None:
    # Returns 2 and 1: mean 1.5, sample variance (0.25 + 0.25) / 1.
    assert vb.close_variance(two_sessions) == pytest.approx(0.5, rel=1e-9)


def test_garman_klass_with_gap_by_hand(two_sessions) -> None:
    # 1² + ½·4² − G·1² and (−1)² + ½·4² − G·2².
    terms = vb.gk_gap_terms(two_sessions)
    assert terms == pytest.approx([9 - G, 9 - 4 * G], rel=1e-9)
    assert terms == pytest.approx([8.6137056389, 7.4548225555], rel=1e-9)
    assert vb.gk_gap_variance(two_sessions) == pytest.approx(9 - 2.5 * G, rel=1e-9)


def test_close_to_range_ratio_by_hand(two_sessions) -> None:
    # Mean r² over mean GK term: r = (2, 1) in the fixture's sessions.
    r2 = np.mean(two_sessions.r**2)
    want = r2 / ((9 - G + 9 - 4 * G) / 2)
    assert vb.close_to_range_ratio(two_sessions) == pytest.approx(want, rel=1e-12)


def test_garman_klass_terms_are_never_negative(history) -> None:
    assert (vb.gk_gap_terms(vb.daily_terms(history)) >= 0).all()


# --- Earnings sessions: excluded from normal variance, sized as the jump ---


def test_normal_sessions_drop_earnings_sessions(history) -> None:
    terms = vb.daily_terms(history)
    assert terms.earn.sum() >= vb.MIN_EVENTS
    normal = terms.normal()
    assert len(normal.r) == len(terms.r) - terms.earn.sum()
    assert not normal.earn.any()
    assert vb.earnings_moves(terms) == pytest.approx(terms.r[terms.earn])
    assert vb.jump_variance(terms) == pytest.approx(np.mean(terms.r[terms.earn] ** 2))


def _scaled_from_last_earnings(history: pd.DataFrame, factor: float) -> pd.DataFrame:
    """Every price from the last earnings session on × factor: that session's
    return changes, every other return, gap and range stays the same."""
    out = history.copy()
    e = np.flatnonzero(out["earn_since"].to_numpy() == 0)[-1]
    out.iloc[e:, out.columns.get_indexer(["open", "high", "low", "close"])] *= factor
    return out


@pytest.mark.parametrize("name", ["cc60-earn", "gk60-earn", "har-earn"])
def test_an_earnings_move_changes_the_jump_only(history, name) -> None:
    shocked = _scaled_from_last_earnings(history, 1.25)
    before, after = vb.daily_terms(history), vb.daily_terms(shocked)
    assert vb.jump_variance(after) > vb.jump_variance(before)
    a, b = fitted(name, history), fitted(name, shocked)
    assert a.normal_variances(before.normal(), H) == pytest.approx(
        b.normal_variances(after.normal(), H), rel=1e-9
    )


def test_gjr_fit_ignores_earnings_moves(history) -> None:
    """On a GJR process (well identified), shocking an earnings session
    leaves the fit unchanged up to rounding in the returns."""
    gjr = _gjr_history(history)
    shocked = _scaled_from_last_earnings(gjr, 1.25)
    a, b = fitted("gjrt-earn", gjr), fitted("gjrt-earn", shocked)
    assert a._params.as_array() == pytest.approx(b._params.as_array(), rel=1e-4)


def test_jump_needs_enough_past_events(history) -> None:
    short = history.iloc[-150:]
    with pytest.raises(ValueError, match="past earnings sessions"):
        vb.jump_variance(vb.daily_terms(short))


# --- Release timing ----------------------------------------------------------


def _timing() -> tuple[np.ndarray, np.ndarray]:
    """30 sessions with releases at 0, 10 and 20. Estimates made at each
    release: 9 (came at 10: error +1), 21 (came at 20: error −1), 28."""
    since = np.array([i - max(e for e in (0, 10, 20) if e <= i) for i in range(30)])
    nxt = np.array([max(9 - i, 0) for i in range(10)] + [0] * 20)
    nxt[10:20] = [max(21 - i, 0) for i in range(10, 20)]
    nxt[20:] = [max(28 - i, 0) for i in range(20, 30)]
    return since, nxt


def test_estimate_errors_by_hand() -> None:
    since, nxt = _timing()
    assert list(vb.estimate_errors(since, nxt)) == [1, -1]


@pytest.mark.parametrize(
    ("t", "want"),
    [
        (25, {2: 0.5, 4: 0.5}),  # estimate 28 = t + 3; errors +1 and −1
        (28, {1: 1.0}),  # estimate t + 0: only the +1 error is still ahead
        (29, {1: 1.0}),  # overdue past every past error: expected next session
        (20, {7: 0.5, 9: 0.5}),
    ],
)
def test_release_probabilities_from_past_errors(monkeypatch, t, want) -> None:
    monkeypatch.setattr(vb, "MIN_EVENTS", 2)
    since, nxt = _timing()
    p = vb.release_probabilities(since[: t + 1], nxt[: t + 1], H)
    expected = np.zeros(H)
    for k, v in want.items():
        expected[k - 1] = v
    assert p == pytest.approx(expected)


@pytest.mark.parametrize(("t", "k"), [(25, 3), (28, 1), (29, 1), (5, 4)])
def test_release_probabilities_from_the_estimate(t, k) -> None:
    since, nxt = _timing()
    p = vb.release_probabilities(since[: t + 1], nxt[: t + 1], H, "estimate")
    assert p[k - 1] == 1.0 and p.sum() == 1.0


def test_release_outside_the_horizon_has_no_mass(monkeypatch) -> None:
    monkeypatch.setattr(vb, "MIN_EVENTS", 2)
    since, nxt = _timing()
    assert vb.release_probabilities(since[:21], nxt[:21], 5).sum() == 0.0


def test_release_probabilities_use_only_the_history(history) -> None:
    """At every cut the probabilities depend only on rows up to the cut, and
    the past errors are those of release pairs inside it."""
    since = history["earn_since"].to_numpy()
    nxt = history["earn_next"].to_numpy()
    for t in range(700, len(history), 97):
        p = vb.release_probabilities(since[: t + 1], nxt[: t + 1], H)
        errors = vb.estimate_errors(since[: t + 1], nxt[: t + 1])
        assert len(errors) == (since[: t + 1] == 0).sum() - 1
        assert p.sum() <= 1 + 1e-12


# --- The mixture distribution -----------------------------------------------


def test_mixture_without_a_release_is_gaussian() -> None:
    normal = 2.0 * np.arange(H + 1)
    q = vb.mixture_quantiles(normal, 50.0, np.zeros(H))
    z = np.array([vb.ndtri(t) for t in QUANTILES])
    assert q == pytest.approx(z * np.sqrt(normal[1:, None]), rel=1e-12)


def test_mixture_with_a_certain_release_replaces_one_session() -> None:
    normal = 2.0 * np.arange(H + 1)
    q = vb.mixture_quantiles(normal, 50.0, np.ones(H))
    z = np.array([vb.ndtri(t) for t in QUANTILES])
    assert q == pytest.approx(z * np.sqrt(normal[:-1, None] + 50.0), rel=1e-12)


def test_mixture_quantiles_solve_the_cdf() -> None:
    normal = 2.0 * np.arange(H + 1)
    w = np.linspace(0.05, 0.95, H)
    q = vb.mixture_quantiles(normal, 50.0, w)
    s0, s1 = np.sqrt(normal[1:]), np.sqrt(normal[:-1] + 50.0)
    cdf = w[:, None] * ndtr(q / s1[:, None]) + (1 - w[:, None]) * ndtr(q / s0[:, None])
    assert cdf == pytest.approx(np.tile(QUANTILES, (H, 1)), abs=1e-10)
    assert (q[:, MEDIAN_INDEX] == 0).all()
    assert q == pytest.approx(-q[:, ::-1], abs=1e-12)
    assert (np.diff(q, axis=1) > 0).all()


# --- The forecasters ---------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_quantiles_are_valid_with_the_naive_median(history, name) -> None:
    q = fitted(name, history).predict(history, H)
    assert q.shape == (H, len(QUANTILES))
    assert np.isfinite(q).all() and (q > 0).all()
    assert (np.diff(q, axis=1) > 0).all()
    assert (q[:, MEDIAN_INDEX] == history["close"].iloc[-1]).all()
    width_95 = q[:, -1] - q[:, 0]
    assert width_95[-1] > width_95[0]


@pytest.mark.parametrize("name", NAMES)
def test_needs_the_v3_input(name) -> None:
    v1 = stock_frame(date(2017, 1, 3), date(2021, 12, 31))
    with pytest.raises(ValueError, match="needs the V3 input"):
        model = MODELS[name]()
        model.fit(v1)
        model.predict(v1, H)


def test_close_vol_matches_naive_vol60_away_from_earnings(history, monkeypatch) -> None:
    """With no earnings session among the last 61 rows and no release
    expected, cc60-earn is naive-vol60."""
    since = history["earn_since"].to_numpy()
    t = int(np.flatnonzero(since >= 61)[-1])
    cut = history.iloc[: t + 1]
    model = MODELS["cc60-earn"]()
    monkeypatch.setattr(model, "release", lambda history, horizon: np.zeros(horizon))
    want = VolScaledNaiveForecaster().predict(cut, H)
    assert model.predict(cut, H) == pytest.approx(want, rel=1e-12)


def test_window_estimators_use_the_last_60_normal_sessions(history) -> None:
    terms = vb.daily_terms(history).normal()
    window = terms.last(60)
    got = MODELS["cc60-earn"]().normal_variances(terms, H)
    assert got == pytest.approx(vb.close_variance(window) * np.arange(H + 1), rel=1e-12)
    # gk60-earn: the window's GK term, rescaled with the whole normal history.
    got = MODELS["gk60-earn"]().normal_variances(terms, H)
    ratio = np.mean(terms.r**2) / np.mean(vb.gk_gap_terms(terms))
    want = vb.gk_gap_variance(window) * ratio * np.arange(H + 1)
    assert got == pytest.approx(want, rel=1e-12)
    with pytest.raises(ValueError, match="needs 60 non-earnings sessions"):
        MODELS["cc60-earn"]().normal_variances(terms.last(59), H)


def test_release_in_the_window_widens_only_from_its_session(
    history, monkeypatch
) -> None:
    """At an origin whose next release is estimated a few sessions ahead,
    cc60-earn is wider than without the jump from that session on. (The
    factory has no earnings jumps of its own, so one is set.)"""
    monkeypatch.setattr(vb, "jump_variance", lambda terms: 100.0)
    since = history["earn_since"].to_numpy()
    nxt = history["earn_next"].to_numpy()
    t = int(np.flatnonzero((nxt == 5) & (since > 30))[-1])
    cut = history.iloc[: t + 1]
    model = MODELS["cc60-earn"]()
    p = model.release(cut, H)
    q = model.log_quantiles(cut, H)
    var = model.normal_variances(vb.daily_terms(cut).normal(), H)
    gauss = vb.ndtri(0.975) * np.sqrt(var[1:])
    before = np.cumsum(p) == 0
    assert q[before, -1] == pytest.approx(gauss[before], rel=1e-12)
    assert (q[~before, -1] > gauss[~before]).all()


# --- HAR ---------------------------------------------------------------------


def test_har_regressors_by_hand() -> None:
    x = vb.har_regressors(np.arange(1.0, 31.0))
    assert np.isnan(x[:21, 1:]).all() and (x[:, 0] == 1).all()
    # s = 21 holds v = 1 … 22: daily 22, weekly mean(18 … 22), monthly mean(1 … 22).
    assert x[21] == pytest.approx([1, 22, 20, 11.5])
    assert x[29] == pytest.approx([1, 30, 28, 19.5])


def test_har_targets_by_hand() -> None:
    y = vb.har_targets(np.arange(10.0), 3)
    assert y[0] == pytest.approx(2.0)  # mean(1, 2, 3)
    assert y[6] == pytest.approx(8.0)  # mean(7, 8, 9)
    assert np.isnan(y[7:]).all()


def test_har_requires_fit(history) -> None:
    with pytest.raises(RuntimeError, match="before fit"):
        MODELS["har-earn"]().predict(history, H)


def test_har_on_constant_volatility_forecasts_its_level(history) -> None:
    """The factory's returns are i.i.d.: every horizon's forecast is close to
    the mean squared return of the normal sessions."""
    model = fitted("har-earn", history)
    normal = vb.daily_terms(history).normal()
    f = model.mean_variances(normal)
    assert f == pytest.approx(np.full(H, np.mean(normal.r**2)), rel=0.25)


def test_har_falls_back_to_the_training_mean(history) -> None:
    model = fitted("har-earn", history)
    model._coef = -np.abs(model._coef)
    f = model.mean_variances(vb.daily_terms(history).normal())
    assert f == pytest.approx(model._fallback)


def test_har_keeps_its_coefficients_between_refits(history) -> None:
    model = fitted("har-earn", history.iloc[:-40])
    coef = model._coef.copy()
    q_old = model.predict(history.iloc[:-40], H)
    q_new = model.predict(history, H)
    assert np.array_equal(model._coef, coef)
    assert not np.allclose(q_old, q_new)


# --- GJR-GARCH(1,1)-t --------------------------------------------------------


PARAMS = vb.GjrParams(omega=0.05, alpha=0.05, gamma=0.10, beta=0.85, nu=6.0)


def test_gjr_simulation_matches_arch_analytic_variance() -> None:
    """The simulated per-session variances match arch's analytic forecast
    for the same parameters, so the GJR term enters on falls."""
    returns = np.random.default_rng(1).standard_normal(1000) * 1.5
    from arch import arch_model

    fixed = arch_model(
        returns, mean="zero", vol="GARCH", p=1, o=1, q=1, dist="t", rescale=False
    ).fix(PARAMS.as_array())
    analytic = fixed.forecast(horizon=10, reindex=False).variance.to_numpy()[-1]
    first = vb.gjr_next_variance(returns, PARAMS)
    assert first == pytest.approx(analytic[0], rel=1e-10)
    cum = vb.simulate_gjr(PARAMS, first, 10, 200_000, np.random.default_rng(0))
    steps = np.diff(cum, axis=1)
    assert (steps**2).mean(axis=0) == pytest.approx(analytic, rel=0.03)


def test_gjr_simulation_has_a_longer_lower_tail() -> None:
    cum = vb.simulate_gjr(PARAMS, 2.0, 20, 50_000, np.random.default_rng(0))
    q = vb.sample_quantiles(cum[:, 1:])
    assert (q[:, MEDIAN_INDEX] == 0).all()
    assert -q[-1, 0] > q[-1, -1]


def _gjr_history(history: pd.DataFrame) -> pd.DataFrame:
    """The factory's sessions and earnings timing with GJR-t returns: close
    from the simulated returns, open = previous close, no extra range."""
    from arch.univariate import GARCH, StudentsT, ZeroMean

    sim = ZeroMean(None, volatility=GARCH(1, 1, 1), distribution=StudentsT(seed=0))
    params = np.array([PARAMS.omega, PARAMS.alpha, PARAMS.gamma, PARAMS.beta, 8.0])
    r = sim.simulate(params, len(history), burn=500).data.to_numpy()
    close = 100 * np.exp(np.cumsum(r) / 100)
    open_ = np.concatenate([[close[0]], close[:-1]])
    out = history.copy()
    out["open"], out["close"] = open_, close
    out["high"], out["low"] = np.maximum(open_, close), np.minimum(open_, close)
    return out


def test_gjr_fit_recovers_a_simulated_process(history) -> None:
    model = fitted("gjrt-earn", _gjr_history(history))
    p = model._params
    assert 0 < p.alpha + p.gamma / 2 + p.beta < 1
    assert p.gamma > 0
    assert 4 < p.nu < 40


def test_gjr_forecasts_are_reproducible(history) -> None:
    model = fitted("gjrt-earn", history)
    q = model.predict(history, H)
    assert np.array_equal(model.predict(history, H), q)
    assert vb.history_seed(history) != vb.history_seed(history.iloc[:-1])


def test_gjr_requires_fit(history) -> None:
    with pytest.raises(RuntimeError, match="before fit"):
        MODELS["gjrt-earn"]().predict(history, H)


# --- In the walk-forward -----------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_runs_in_the_walk_forward(history, name) -> None:
    origins = forecast_origins(history.index, date(2021, 10, 29), date(2021, 12, 31))
    df, stats = generate_forecasts(MODELS[name](), history, origins)
    assert len(df) == len(origins) * H
    assert stats.crossed_quantiles == 0
    every = MODELS[name].refit_every
    want = {None: 1, 1: len(origins), 20: 2}[every]
    assert len(stats.fit_dates) == want


def test_refit_schedules_follow_spec() -> None:
    for name in ("cc60-earn", "gk60-earn"):
        assert MODELS[name].refit_every is None
    assert MODELS["har-earn"].refit_every == 1
    assert MODELS["gjrt-earn"].refit_every == 20
    assert not any(MODELS[n].pooled for n in NAMES)


# --- GJR non-convergence (spec §6, D13) -------------------------------------


class _Result:
    def __init__(self, flag: int, params) -> None:
        self.convergence_flag = flag
        self.params = params


def test_gjr_keeps_the_previous_fit_when_a_refit_fails(history, monkeypatch) -> None:
    model = fitted("gjrt-earn", history)
    good = model._params
    real = vb._gjr_model

    class _Failing:
        def __init__(self, returns) -> None:
            self.inner = real(returns)

        def fit(self, **kwargs):
            res = self.inner.fit(**kwargs)
            return _Result(4, res.params * 2)

    monkeypatch.setattr(vb, "_gjr_model", _Failing)
    model.fit(history)
    assert model._params == good
    assert model.failed_fits == [str(history.index[-1].date())]


def test_gjr_stops_when_the_first_fit_fails(history, monkeypatch) -> None:
    real = vb._gjr_model

    class _Failing:
        def __init__(self, returns) -> None:
            self.inner = real(returns)

        def fit(self, **kwargs):
            return _Result(4, self.inner.fit(**kwargs).params)

    monkeypatch.setattr(vb, "_gjr_model", _Failing)
    with pytest.raises(RuntimeError, match="first fit did not converge"):
        MODELS["gjrt-earn"]().fit(history)
