"""XGBoost: features, targets, pooled fits and their cache, leakage, and the
inner validation. Real xgboost with tiny settings (fast enough for CI)."""

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from fintech_larper.calendar import xnys_sessions
from fintech_larper.config import (
    EVAL_END,
    HISTORY_START,
    MAX_HORIZON,
    QUANTILES,
    SYMBOLS,
    TRAIN_END,
)
from fintech_larper.evaluation.runner import generate_forecasts, run_config
from fintech_larper.evaluation.walk_forward import forecast_origins, refit_dates
from fintech_larper.models import MODELS, xgb
from fintech_larper.models.xgb import (
    EARNINGS_FEATURES,
    FEATURE_GROUPS,
    FEATURES,
    INNER_TRAIN_END,
    INNER_VALID_START,
    LOOKBACK,
    MARKET_FEATURES,
    RECORD,
    SEED_REPEATS,
    VOLUME_FEATURES,
    TreeSettings,
    XGBoostForecaster,
    crps,
    examples,
    feature_frame,
    feature_names,
    gaussian_reference,
    inner_score,
    inner_split,
    inner_validation,
    pooled_rows,
    scale,
    select,
    selected_settings,
    train_booster,
)
from tests.factories import stock_frame

H = MAX_HORIZON
TINY = TreeSettings(max_depth=2, min_child_weight=5, rounds=5)
TEST_TRAIN_END, TEST_EVAL_END = date(2024, 4, 30), date(2024, 7, 31)


@pytest.fixture
def pool() -> dict[str, pd.DataFrame]:
    return {
        t: stock_frame(date(2023, 1, 3), date(2024, 9, 1), seed=i)
        for i, t in enumerate(SYMBOLS)
    }


def model(tmp_path, **kwargs) -> XGBoostForecaster:
    kwargs.setdefault("settings", TINY)
    return XGBoostForecaster(models_dir=tmp_path, **kwargs)


def origins_of(frame: pd.DataFrame) -> pd.DatetimeIndex:
    return forecast_origins(frame.index, TEST_TRAIN_END, TEST_EVAL_END, H)


def forecasts(m, pool, ticker="NVDA") -> pd.DataFrame:
    df, _ = generate_forecasts(m, pool[ticker], origins_of(pool[ticker]), pool=pool)
    return df


# --- Registration and configuration ---------------------------------------------


def test_registered_as_a_pooled_quantile_model() -> None:
    cls = MODELS["xgboost"]
    assert cls is XGBoostForecaster
    assert cls.pooled and cls.output == "quantiles"
    assert tuple(cls.native_levels) == QUANTILES


def test_refits_every_20_origins_59_times() -> None:
    sessions = xnys_sessions(HISTORY_START, EVAL_END)
    refits = refit_dates(forecast_origins(sessions), XGBoostForecaster.refit_every)
    assert len(refits) == 59
    assert refits[0].date().isoformat() == "2021-12-31"
    assert refits[-1].date().isoformat() == "2026-08-18"


def test_config_records_the_settings_and_features(tmp_path) -> None:
    config = run_config(model(tmp_path))
    assert config["settings"] == TINY.as_dict()
    assert config["features"] == list(FEATURES)
    assert config["pooled"] == sorted(SYMBOLS)
    json.dumps(config)  # stored as JSONB


def test_the_recorded_selection_is_used_by_default() -> None:
    assert selected_settings() == TreeSettings(
        max_depth=2, min_child_weight=100, rounds=100
    )


def test_fit_needs_the_inner_validation_result(tmp_path, pool, monkeypatch) -> None:
    monkeypatch.setattr(xgb, "MAX_DEPTH", None)
    assert selected_settings() is None
    with pytest.raises(RuntimeError, match="xgboost-validate"):
        XGBoostForecaster(models_dir=tmp_path).fit_pooled(pool)


def test_fit_needs_every_stock(tmp_path, pool) -> None:
    with pytest.raises(ValueError, match="trained on"):
        model(tmp_path).fit_pooled({"NVDA": pool["NVDA"]})


# --- Features and targets -----------------------------------------------------


def test_features_are_scale_free(pool) -> None:
    frame = pool["NVDA"]
    assert np.allclose(
        feature_frame(frame).drop(columns="scale"),
        feature_frame(frame * 37.5).drop(columns="scale"),
        equal_nan=True,
    )
    assert np.allclose(scale(frame), scale(frame * 37.5), equal_nan=True)


def test_features_need_lookback_sessions_and_nothing_after(pool) -> None:
    frame = pool["NVDA"]
    table = feature_frame(frame)
    complete = table.notna().all(axis=1)
    assert not complete.iloc[: LOOKBACK - 1].any()
    assert complete.iloc[LOOKBACK - 1 :].all()
    # A forecast sees bit for bit the features training saw for that session.
    for end in range(LOOKBACK, len(frame), 17):
        tail = feature_frame(frame.iloc[end - LOOKBACK : end]).iloc[-1]
        assert np.array_equal(tail.to_numpy(), table.iloc[end - 1].to_numpy())


def test_feature_definitions(pool) -> None:
    frame = pool["XOM"]
    t = 100
    row = feature_frame(frame).iloc[t]
    c, o, h, low = (frame[col].to_numpy() for col in ("close", "open", "high", "low"))
    r = 100 * np.diff(np.log(c))
    s = np.std(r[t - 60 : t], ddof=1)
    assert row["scale"] == pytest.approx(s)
    assert row["ret5"] == pytest.approx(100 * np.log(c[t] / c[t - 5]) / (s * 5**0.5))
    assert row["vol5"] == pytest.approx(np.std(r[t - 5 : t], ddof=1) / s)
    assert row["range5"] == pytest.approx(
        np.mean(100 * np.log(h[t - 4 : t + 1] / low[t - 4 : t + 1])) / s
    )
    assert row["gap"] == pytest.approx(100 * np.log(o[t] / c[t - 1]) / s)
    assert row["close_location"] == pytest.approx((c[t] - low[t]) / (h[t] - low[t]))
    window = c[t - 39 : t + 1]
    assert row["z40"] == pytest.approx((c[t] - window.mean()) / np.std(window, ddof=1))
    assert row["high60"] == pytest.approx(
        100 * np.log(h[t - 59 : t + 1].max() / c[t]) / s
    )


def test_targets_are_scaled_h_session_returns(pool) -> None:
    frame = pool["HAE"]
    for h in (1, 7, 20):
        table = examples(frame, h)
        c = frame["close"]
        t = table.index[5]
        expected = (
            100 * np.log(c.shift(-h)[t] / c[t]) / (table.loc[t, "scale"] * h**0.5)
        )
        assert table.loc[t, "y"] == pytest.approx(expected)
        assert table["y"].isna().sum() == h  # the last h sessions have no target
        assert table.loc[t, "first"] == frame.index[frame.index.get_loc(t) + 1]


def test_crps_is_the_scorers_formula() -> None:
    rng = np.random.default_rng(0)
    q, y = np.sort(rng.normal(size=(50, 9)), axis=1), rng.normal(size=50)
    levels = np.array(QUANTILES)
    pinball = np.maximum(levels * (y[:, None] - q), (levels - 1) * (y[:, None] - q))
    assert crps(q, y) == pytest.approx(2 * pinball.mean())


# --- Fits, forecasts and the cache -------------------------------------------------


def test_forecasts_are_positive_prices_for_every_horizon(tmp_path, pool) -> None:
    df = forecasts(model(tmp_path), pool)
    q = np.stack(df["quantiles"])
    assert len(df) == len(origins_of(pool["NVDA"])) * H
    assert np.isfinite(q).all() and (q > 0).all()
    assert (np.diff(q, axis=1) >= 0).all()  # sorted by the runner


def test_quantiles_map_back_to_prices(tmp_path, pool) -> None:
    class Constant:
        def inplace_predict(self, x):
            return np.array([np.linspace(-2, 2, 9)])

    m = model(tmp_path)
    m._boosters = [Constant()] * H
    history = pool["FDS"]
    out = m.predict(history, H)
    s = scale(history)[-1]
    close = history["close"].iloc[-1]
    for h in (1, 20):
        expected = close * np.exp(np.linspace(-2, 2, 9) * s * np.sqrt(h) / 100)
        assert np.allclose(out[h - 1], expected)


def test_boosters_are_trained_once_and_reused(tmp_path, pool, monkeypatch) -> None:
    calls = []
    real = xgb.train_booster
    monkeypatch.setattr(
        xgb,
        "train_booster",
        lambda rows, s, r=None: calls.append(rows) or real(rows, s, r),
    )
    first, second = model(tmp_path), model(tmp_path)
    a = forecasts(first, pool, "NVDA")
    forecasts(second, pool, "XOM")

    refits = refit_dates(origins_of(pool["NVDA"]), XGBoostForecaster.refit_every)
    assert len(calls) == len(refits) * H  # the second stock trains nothing
    assert first.artifacts() == second.artifacts()
    record = json.loads(first.artifacts()[0].read_text())
    assert record["refit_date"] == refits[0].date().isoformat()
    assert record["settings"] == TINY.as_dict()
    assert sorted(record["files"]) == [f"h{h:02d}.ubj" for h in range(1, H + 1)]
    # Training rows: every complete session with t+h <= refit, all stocks.
    for h in (1, 20):
        expected = {
            t: int(examples(f.loc[: refits[0]], h)["y"].notna().sum())
            for t, f in pool.items()
        }
        assert record["rows"][str(h)] == expected

    # A resumed run loads the cache and forecasts identically.
    again = forecasts(model(tmp_path), pool, "NVDA")
    assert len(calls) == len(refits) * H
    assert np.array_equal(np.stack(a["quantiles"]), np.stack(again["quantiles"]))


def test_unusable_cache_entries_are_rejected(tmp_path, pool) -> None:
    upto = {t: f.loc[: pd.Timestamp(TEST_TRAIN_END)] for t, f in pool.items()}
    model(tmp_path).fit_pooled(upto)
    booster = next(tmp_path.rglob("h07.ubj"))
    booster.write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="h07.ubj does not match"):
        model(tmp_path).fit_pooled(upto)
    booster.unlink()
    with pytest.raises(RuntimeError, match="h07.ubj is missing.*Delete"):
        model(tmp_path).fit_pooled(upto)
    record_path = booster.parent / RECORD
    record = json.loads(record_path.read_text())
    del record["files"]["h07.ubj"]
    record_path.write_text(json.dumps(record))
    with pytest.raises(RuntimeError, match="h07.ubj is not in its record"):
        model(tmp_path).fit_pooled(upto)


def test_other_settings_train_again(tmp_path, pool) -> None:
    upto = {t: f.loc[: pd.Timestamp(TEST_TRAIN_END)] for t, f in pool.items()}
    model(tmp_path).fit_pooled(upto)
    model(tmp_path, settings=TreeSettings(3, 5, 5)).fit_pooled(upto)
    assert len(list(tmp_path.rglob(RECORD))) == 2


def test_future_rows_reach_neither_training_nor_earlier_forecasts(
    tmp_path, pool
) -> None:
    origins = origins_of(pool["NVDA"])
    cut = origins[len(origins) // 2]
    rng = np.random.default_rng(1)
    poisoned = {}
    for t, f in pool.items():
        f = f.copy()
        after = f.index > cut
        f.loc[after] *= rng.uniform(0.5, 2.0, size=(after.sum(), 1))
        poisoned[t] = f

    clean = forecasts(model(tmp_path / "clean"), pool)
    dirty = forecasts(model(tmp_path / "dirty"), poisoned)
    before = clean["origin_date"] <= cut
    q_clean, q_dirty = np.stack(clean["quantiles"]), np.stack(dirty["quantiles"])
    assert np.array_equal(q_clean[before], q_dirty[before])
    assert not np.array_equal(q_clean[~before], q_dirty[~before])


# --- Inner validation (spec §3) -------------------------------------------------


@pytest.fixture
def long_pool() -> dict[str, pd.DataFrame]:
    return {
        t: stock_frame(date(2019, 6, 3), date(2022, 3, 1), seed=i)
        for i, t in enumerate(SYMBOLS)
    }


def test_inner_split_uses_data_up_to_2021_only(long_pool) -> None:
    sessions = long_pool["NVDA"].index
    valid_origins = {}
    for h in (1, 20):
        train, valid = inner_split(long_pool, h)
        target = {
            t: sessions[sessions.get_indexer(train.origin[train.ticker == t]) + h]
            for t in SYMBOLS
        }
        assert max(d.max() for d in target.values()) <= pd.Timestamp(INNER_TRAIN_END)
        valid_origins[h] = valid.origin
        first = sessions[sessions.get_indexer(valid.origin) + 1]
        last = sessions[sessions.get_indexer(valid.origin) + MAX_HORIZON]
        assert first.min() >= pd.Timestamp(INNER_VALID_START)
        assert last.max() <= pd.Timestamp(TRAIN_END)
    assert valid_origins[1].equals(valid_origins[20])  # one origin set

    poisoned = {t: f.copy() for t, f in long_pool.items()}
    for f in poisoned.values():
        f.loc[f.index > pd.Timestamp(TRAIN_END)] *= 3.0
    for a, b in zip(inner_split(long_pool, 5), inner_split(poisoned, 5), strict=True):
        assert np.array_equal(a.x, b.x) and np.array_equal(a.y, b.y)


def entry(depth, weight, rounds, loss, seed=0):
    return {
        "max_depth": depth,
        "min_child_weight": weight,
        "rounds": rounds,
        "seed": seed,
        "valid_crps": loss,
    }


def test_select_breaks_ties_toward_the_simpler_model() -> None:
    results = [
        entry(4, 10, 100, 0.50001),
        entry(2, 10, 200, 0.49999),
        entry(2, 100, 100, 0.50002),
        entry(3, 100, 100, 0.50),
        entry(2, 10, 50, 0.40, seed=1),  # extra seeds never compete
    ]
    # 0.5000 everywhere at 4 decimals: fewer rounds, shallower, larger leaves.
    assert select(results) == results[2]


def test_truncated_rounds_equal_a_shorter_fit(pool) -> None:
    rows = pooled_rows(pool, 3)
    long = train_booster(rows, TreeSettings(2, 5, 20))
    short = train_booster(rows, TreeSettings(2, 5, 7))
    assert np.array_equal(
        long.inplace_predict(rows.x, iteration_range=(0, 7)),
        short.inplace_predict(rows.x),
    )


def test_inner_validation_runs_the_grid_then_the_extra_seeds(
    long_pool, monkeypatch
) -> None:
    monkeypatch.setattr(xgb, "GRID_DEPTHS", (1, 2))
    monkeypatch.setattr(xgb, "GRID_MIN_CHILD_WEIGHTS", (5,))
    monkeypatch.setattr(xgb, "GRID_ROUNDS", (2, 4))
    seen = []
    summary = inner_validation(long_pool, on_result=seen.append)

    grid = [r for r in summary["results"] if r["seed"] == 0]
    assert len(grid) == 4 and seen == summary["results"]
    best = select(grid)
    assert summary["selected"] == {
        "max_depth": best["max_depth"],
        "min_child_weight": best["min_child_weight"],
        "rounds": best["rounds"],
    }
    extra = [r for r in summary["results"] if r["seed"] != 0]
    assert [r["seed"] for r in extra] == list(SEED_REPEATS)
    assert all(r["rounds"] == best["rounds"] for r in extra)
    assert all(len(r["by_horizon"]) == MAX_HORIZON for r in summary["results"])
    reference = [gaussian_reference(inner_split(long_pool, h)[1]) for h in (1, 20)]
    assert summary["gaussian_by_horizon"][0] == pytest.approx(reference[0])
    assert summary["gaussian_by_horizon"][-1] == pytest.approx(reference[1])


def test_inner_score_equals_the_grid_entry_with_the_same_settings(
    long_pool, monkeypatch
) -> None:
    monkeypatch.setattr(xgb, "GRID_DEPTHS", (TINY.max_depth,))
    monkeypatch.setattr(xgb, "GRID_MIN_CHILD_WEIGHTS", (TINY.min_child_weight,))
    monkeypatch.setattr(xgb, "GRID_ROUNDS", (TINY.rounds,))
    entry = inner_validation(long_pool)["results"][0]
    score = inner_score(long_pool, TINY)
    assert score["valid_crps"] == pytest.approx(entry["valid_crps"], rel=1e-12)
    assert score["features"] == list(FEATURES)


# --- V2: volume features (V2 spec §3) ---------------------------------------------


@pytest.fixture
def pool_v2() -> dict[str, pd.DataFrame]:
    return {
        t: stock_frame(date(2023, 1, 3), date(2024, 9, 1), seed=i, input_version="V2")
        for i, t in enumerate(SYMBOLS)
    }


def test_volume_adds_three_features_and_changes_nothing_else(pool, pool_v2) -> None:
    v1, v2 = pool["NVDA"], pool_v2["NVDA"]
    assert feature_names(v1.columns) == FEATURES
    assert feature_names(v2.columns) == FEATURES + VOLUME_FEATURES
    table = feature_frame(v2)
    pd.testing.assert_frame_equal(table[list(FEATURES)], feature_frame(v1))
    for h in (1, 20):
        assert examples(v2, h).index.equals(examples(v1, h).index)


def test_volume_feature_definitions(pool_v2) -> None:
    frame = pool_v2["NVDA"]
    table = feature_frame(frame)
    v = frame["volume"].to_numpy(dtype=float)
    t = 150
    base = v[t - 59 : t + 1].mean()
    assert table["volume1"].iloc[t] == pytest.approx(np.log(v[t] / base))
    assert table["volume5"].iloc[t] == pytest.approx(
        np.log(v[t - 4 : t + 1].mean() / base)
    )
    assert table["volume20"].iloc[t] == pytest.approx(
        np.log(v[t - 19 : t + 1].mean() / base)
    )
    # Ratios: a stock's share count does not matter.
    scaled = feature_frame(frame.assign(volume=frame["volume"] * 7.0))
    np.testing.assert_allclose(
        scaled[list(VOLUME_FEATURES)],
        table[list(VOLUME_FEATURES)],
        rtol=1e-12,
        atol=1e-12,
    )
    # A forecast's 61-session tail gives the same features as the full history.
    tail = feature_frame(frame.iloc[t - LOOKBACK + 1 : t + 1]).iloc[-1]
    names = list(feature_names(frame.columns))
    assert np.array_equal(tail[names].to_numpy(), table[names].iloc[t].to_numpy())


def test_volume_must_be_positive(pool_v2) -> None:
    frame = pool_v2["NVDA"].copy()
    frame.iloc[10, frame.columns.get_loc("volume")] = 0
    with pytest.raises(ValueError, match="volume must be positive"):
        feature_frame(frame)


def test_pooled_stocks_must_share_their_inputs(pool, pool_v2) -> None:
    mixed = dict(pool) | {"NVDA": pool_v2["NVDA"]}
    with pytest.raises(ValueError, match="same input columns"):
        pooled_rows(mixed, 1)


def test_v2_boosters_use_volume_and_are_cached_apart(tmp_path, pool, pool_v2) -> None:
    cut = pd.Timestamp(TEST_TRAIN_END)
    up1 = {t: f.loc[:cut] for t, f in pool.items()}
    up2 = {t: f.loc[:cut] for t, f in pool_v2.items()}
    m1, m2 = model(tmp_path), model(tmp_path)
    m1.fit_pooled(up1)
    m2.fit_pooled(up2)
    assert len(list(tmp_path.rglob(RECORD))) == 2
    assert m1._boosters[0].feature_names == list(FEATURES)
    assert m2._boosters[0].feature_names == list(FEATURES + VOLUME_FEATURES)
    assert not np.allclose(m1.predict(up1["NVDA"], H), m2.predict(up2["NVDA"], H))


def test_future_volume_reaches_no_earlier_forecast(tmp_path, pool_v2) -> None:
    origins = origins_of(pool_v2["NVDA"])
    cut = origins[len(origins) // 2]
    rng = np.random.default_rng(2)
    poisoned = {}
    for t, f in pool_v2.items():
        f = f.astype({"volume": float})
        after = f.index > cut
        f.loc[after, "volume"] *= rng.uniform(0.2, 5.0, size=after.sum())
        poisoned[t] = f
    clean = forecasts(model(tmp_path / "clean"), pool_v2)
    dirty = forecasts(model(tmp_path / "dirty"), poisoned)
    before = clean["origin_date"] <= cut
    q_clean, q_dirty = np.stack(clean["quantiles"]), np.stack(dirty["quantiles"])
    assert np.array_equal(q_clean[before], q_dirty[before])
    assert not np.array_equal(q_clean[~before], q_dirty[~before])


def test_inner_score_with_volume_uses_the_same_rows(long_pool) -> None:
    long_v2 = {
        t: stock_frame(date(2019, 6, 3), date(2022, 3, 1), seed=i, input_version="V2")
        for i, t in enumerate(SYMBOLS)
    }
    v1, v2 = inner_score(long_pool, TINY), inner_score(long_v2, TINY)
    assert v2["features"] == list(FEATURES + VOLUME_FEATURES)
    assert (v2["train_rows"], v2["valid_rows"]) == (v1["train_rows"], v1["valid_rows"])


# --- V3: market and earnings features (V3 spec §3) --------------------------------

V3_FEATURES = FEATURES + VOLUME_FEATURES + MARKET_FEATURES + EARNINGS_FEATURES


@pytest.fixture
def pool_v3() -> dict[str, pd.DataFrame]:
    return {
        t: stock_frame(date(2023, 1, 3), date(2024, 9, 1), seed=i, input_version="V3")
        for i, t in enumerate(SYMBOLS)
    }


def test_v3_adds_ten_features_and_changes_nothing_else(pool_v2, pool_v3) -> None:
    v2, v3 = pool_v2["NVDA"], pool_v3["NVDA"]
    assert feature_names(v3.columns) == V3_FEATURES
    assert len(V3_FEATURES) == 32
    assert sum(len(g) for g in FEATURE_GROUPS.values()) == 32
    table = feature_frame(v3)
    names = list(FEATURES + VOLUME_FEATURES)
    pd.testing.assert_frame_equal(table[names], feature_frame(v2))
    # Every V2 training row is a V3 training row and vice versa.
    for h in (1, 20):
        assert examples(v3, h).index.equals(examples(v2, h).index)


def test_market_feature_definitions(pool_v3) -> None:
    frame = pool_v3["FDS"]
    t = 150
    row = feature_frame(frame).iloc[t]
    c = frame["close"].to_numpy()
    m = frame["market_close"].to_numpy()
    x = frame["vix_close"].to_numpy()
    r, rm = 100 * np.diff(np.log(c)), 100 * np.diff(np.log(m))
    s, sm = np.std(r[t - 60 : t], ddof=1), np.std(rm[t - 60 : t], ddof=1)
    for k in (1, 5, 20):
        assert row[f"mkt_ret{k}"] == pytest.approx(
            100 * np.log(m[t] / m[t - k]) / (sm * k**0.5)
        )
    assert row["mkt_vol20"] == pytest.approx(np.std(rm[t - 20 : t], ddof=1) / sm)
    assert row["corr60"] == pytest.approx(
        np.corrcoef(r[t - 60 : t], rm[t - 60 : t])[0, 1]
    )
    assert row["vix_stock"] == pytest.approx(np.log(x[t] / (s * 252**0.5)))
    assert row["vix_market"] == pytest.approx(np.log(x[t] / (sm * 252**0.5)))
    assert row["vix_change5"] == pytest.approx(np.log(x[t] / x[t - 5]))
    assert row["earn_since"] == frame["earn_since"].iloc[t]
    assert row["earn_next"] == frame["earn_next"].iloc[t]


def test_v3_features_of_a_tail_equal_the_full_history(pool_v3) -> None:
    frame = pool_v3["JJSF"]
    table = feature_frame(frame)
    for end in range(LOOKBACK, len(frame), 17):
        tail = feature_frame(frame.iloc[end - LOOKBACK : end]).iloc[-1]
        assert np.array_equal(tail.to_numpy(), table.iloc[end - 1].to_numpy())


def test_v3_features_are_scale_free(pool_v3) -> None:
    frame = pool_v3["NVDA"]
    scaled = frame.assign(
        **{c: frame[c] * 37.5 for c in ("open", "high", "low", "close")},
        market_close=frame["market_close"] * 3.0,
    )
    names = list(MARKET_FEATURES)
    np.testing.assert_allclose(
        feature_frame(scaled)[names], feature_frame(frame)[names], atol=1e-9
    )


@pytest.mark.parametrize("column", ["market_close", "vix_close"])
def test_market_closes_must_be_positive(pool_v3, column) -> None:
    frame = pool_v3["NVDA"].copy()
    frame.iloc[10, frame.columns.get_loc(column)] = 0
    with pytest.raises(ValueError, match=f"{column} must be positive"):
        feature_frame(frame)


def test_earnings_timing_must_be_non_negative(pool_v3) -> None:
    frame = pool_v3["NVDA"].copy()
    frame.iloc[10, frame.columns.get_loc("earn_next")] = np.nan
    with pytest.raises(ValueError, match="earn_next must be finite"):
        feature_frame(frame)


def test_v3_boosters_are_cached_apart_and_report_group_gain(
    tmp_path, pool_v2, pool_v3
) -> None:
    cut = pd.Timestamp(TEST_TRAIN_END)
    up2 = {t: f.loc[:cut] for t, f in pool_v2.items()}
    up3 = {t: f.loc[:cut] for t, f in pool_v3.items()}
    m2, m3 = model(tmp_path), model(tmp_path)
    assert not m3.load_cached(up3)
    m2.fit_pooled(up2)
    m3.fit_pooled(up3)
    assert len(list(tmp_path.rglob(RECORD))) == 2
    assert m3._boosters[0].feature_names == list(V3_FEATURES)
    record = json.loads((m3.cache_entry(up3)[0] / RECORD).read_text())
    assert record["features"] == list(V3_FEATURES)

    gain = m3.group_gain()
    assert list(gain) == list(FEATURE_GROUPS)
    total = sum(
        sum(b.get_score(importance_type="total_gain").values()) for b in m3._boosters
    )
    assert sum(gain.values()) == pytest.approx(total)
    assert gain["market"] + gain["earnings"] > 0  # the tiny trees use them

    # A fresh model finds the same fit by its key and loads it.
    fresh = model(tmp_path)
    assert fresh.load_cached(up3)
    assert fresh.group_gain() == gain


def test_future_market_and_earnings_reach_no_earlier_forecast(
    tmp_path, pool_v3
) -> None:
    origins = origins_of(pool_v3["NVDA"])
    cut = origins[len(origins) // 2]
    rng = np.random.default_rng(3)
    poisoned = {}
    for t, f in pool_v3.items():
        f = f.copy()
        after = f.index > cut
        for column in ("market_close", "vix_close"):
            f.loc[after, column] *= rng.uniform(0.5, 2.0, size=after.sum())
        for column in EARNINGS_FEATURES:
            f.loc[after, column] = rng.integers(0, 70, size=after.sum())
        poisoned[t] = f
    clean = forecasts(model(tmp_path / "clean"), pool_v3)
    dirty = forecasts(model(tmp_path / "dirty"), poisoned)
    before = clean["origin_date"] <= cut
    q_clean, q_dirty = np.stack(clean["quantiles"]), np.stack(dirty["quantiles"])
    assert np.array_equal(q_clean[before], q_dirty[before])
    assert not np.array_equal(q_clean[~before], q_dirty[~before])


def test_inner_score_with_v3_uses_the_same_rows(long_pool) -> None:
    def frames(version: str) -> dict[str, pd.DataFrame]:
        return {
            t: stock_frame(
                date(2019, 6, 3), date(2022, 3, 1), seed=i, input_version=version
            )
            for i, t in enumerate(SYMBOLS)
        }

    v2, v3 = inner_score(frames("V2"), TINY), inner_score(frames("V3"), TINY)
    assert v3["features"] == list(V3_FEATURES)
    assert (v3["train_rows"], v3["valid_rows"]) == (v2["train_rows"], v2["valid_rows"])
