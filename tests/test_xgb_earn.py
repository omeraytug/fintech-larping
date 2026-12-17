"""xgboost-earn (docs/XGBOOST_EARN_SPEC.md): cc60-earn's quantities as of
every row, the scaled target and jump features, the 8-event row rule, the
forecast against cc60-earn's, the cache, and leakage. Real xgboost with tiny
settings."""

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtri

from fintech_larper.config import MAX_HORIZON, QUANTILES, SYMBOLS
from fintech_larper.evaluation.runner import generate_forecasts
from fintech_larper.evaluation.walk_forward import forecast_origins
from fintech_larper.models import MODELS, xgb
from fintech_larper.models.vol_baselines import MIN_EVENTS
from fintech_larper.models.xgb import RECORD, TreeSettings, XGBoostForecaster
from fintech_larper.models.xgb_earn import (
    JUMP_FEATURES,
    XGBoostEarnForecaster,
    XGBoostV3RowsInner,
    cc60_quantities,
    earn_examples,
    earn_rows,
    earnings_asof,
    leaf_cover,
)
from tests.factories import stock_frame

H = MAX_HORIZON
TINY = TreeSettings(max_depth=2, min_child_weight=5, rounds=5)
TRAIN_END, EVAL_END = date(2024, 4, 30), date(2024, 7, 31)
Z = ndtri(np.asarray(QUANTILES))


@pytest.fixture(scope="module")
def pool() -> dict[str, pd.DataFrame]:
    """Long enough for 8 past estimate errors (9 releases) well before the
    training cut."""
    return {
        t: stock_frame(date(2021, 1, 4), date(2024, 9, 1), seed=i, input_version="V3")
        for i, t in enumerate(SYMBOLS)
    }


def model(tmp_path, cls=XGBoostEarnForecaster, **kwargs):
    kwargs.setdefault("settings", TINY)
    return cls(models_dir=tmp_path, **kwargs)


def origins_of(frame: pd.DataFrame) -> pd.DatetimeIndex:
    return forecast_origins(frame.index, TRAIN_END, EVAL_END, H)


def forecasts(m, pool, ticker="NVDA") -> pd.DataFrame:
    df, _ = generate_forecasts(m, pool[ticker], origins_of(pool[ticker]), pool=pool)
    return df


def cut(pool, end=TRAIN_END) -> dict[str, pd.DataFrame]:
    return {t: f.loc[: pd.Timestamp(end)] for t, f in pool.items()}


# --- Registration and configuration --------------------------------------------


def test_registered_as_a_pooled_xgboost_refit_every_20() -> None:
    cls = MODELS["xgboost-earn"]
    assert cls is XGBoostEarnForecaster
    assert issubclass(cls, XGBoostForecaster)
    assert (cls.pooled, cls.refit_every, cls.version) == (True, 20, "1")


def test_config_records_the_scale_features_and_row_rule(tmp_path) -> None:
    config = model(tmp_path).config()
    assert config["target"] == "100*ln(P[t+h]/P[t]) / sqrt(V[t,h])"
    assert set(config["jump_features"]) == set(JUMP_FEATURES)
    assert config["min_events"] == MIN_EVENTS == 8
    assert config["settings"] == TINY.as_dict()


# --- cc60-earn's quantities as of every row (spec §3.4, §6) ----------------------


def test_asof_values_equal_cc60_earn_on_every_prefix(pool) -> None:
    frame = pool["XOM"]
    table = earnings_asof(frame)
    usable = table.notna().all(axis=1).to_numpy()
    assert 0 < usable.sum() < len(frame)
    for i in range(0, len(frame), 3):
        prefix = frame.iloc[: i + 1]
        if not usable[i]:
            with pytest.raises(ValueError, match="needs"):
                cc60_quantities(prefix, H)
            continue
        var_c, jump, w = cc60_quantities(prefix, H)
        assert np.array_equal(table.iloc[i].to_numpy(), [var_c, jump, *w])


def test_asof_rows_ignore_every_later_row(pool) -> None:
    frame = pool["FDS"]
    i = len(frame) - 150
    changed = frame.copy()
    after = changed.index > changed.index[i]
    rng = np.random.default_rng(5)
    for column in ("open", "high", "low", "close"):
        changed.loc[after, column] *= rng.uniform(0.7, 1.4, after.sum())
    changed.loc[after, "earn_since"] = rng.integers(0, 70, after.sum())
    changed.loc[after, "earn_next"] = rng.integers(0, 70, after.sum())
    # A release at i + 1 with a large move: it must not enter row i's jump.
    changed.iloc[i + 1, changed.columns.get_loc("earn_since")] = 0
    changed.iloc[i + 1, changed.columns.get_loc("close")] *= 1.3
    before = earnings_asof(frame).iloc[: i + 1]
    assert earnings_asof(changed).iloc[: i + 1].equals(before)


def test_rows_before_the_minimum_have_no_quantities(pool) -> None:
    frame = pool["NVDA"]
    table = earnings_asof(frame)
    first = table.notna().all(axis=1).to_numpy().argmax()
    events = int((frame["earn_since"].iloc[1 : first + 1] == 0).sum())
    assert events >= MIN_EVENTS + 1  # 8 errors take 9 releases
    assert table.iloc[:first].isna().any(axis=1).all()


# --- Target and features (spec §3.2, §3.3) ---------------------------------------


@pytest.mark.parametrize("h", [1, 5, 20])
def test_target_is_the_move_over_cc60_earns_std(pool, h) -> None:
    frame = pool["HAE"]
    asof = earnings_asof(frame)
    table = earn_examples(frame, h, asof)
    table = table[table["usable"] & table["y"].notna()]
    a = asof.loc[table.index]
    variance = h * a["var_c"] + a[f"w{h}"] * (a["jump"] - a["var_c"])
    log_c = 100 * np.log(frame["close"])
    move = (log_c.shift(-h) - log_c).loc[table.index]
    assert np.allclose(table["y"] * np.sqrt(variance), move)
    assert np.allclose(table["y_sigma"] * table["scale"] * np.sqrt(h), move)
    assert np.allclose(table["earn_w"], a[f"w{h}"])
    assert np.allclose(table["earn_size"], np.log(a["jump"] / a["var_c"]))
    # Without a possible release the scale is the cleaned volatility alone.
    quiet = a[f"w{h}"] == 0
    assert quiet.any()
    assert np.allclose((table["y"] * np.sqrt(h * a["var_c"]))[quiet], move[quiet])


def test_training_rows_drop_what_cc60_earn_refuses(pool) -> None:
    histories = cut(pool)
    asof = {t: earnings_asof(f) for t, f in histories.items()}
    for h in (1, 20):
        rows = earn_rows(histories, h, asof)
        v3 = xgb.pooled_rows(histories, h)
        assert rows.features == v3.features + JUMP_FEATURES
        kept, all_rows = rows.counts(), v3.counts()
        assert all(kept[t] + rows.dropped[t] == all_rows[t] for t in SYMBOLS)
        assert all(rows.dropped[t] > 0 for t in SYMBOLS)
        assert np.isfinite(rows.x).all() and np.isfinite(rows.y).all()
        # The row-loss control: the same rows with V3's features and target.
        control = earn_rows(histories, h, asof, target="sigma")
        assert control.origin.equals(rows.origin)
        assert control.features == v3.features
        same = pd.MultiIndex.from_arrays([v3.ticker, v3.origin]).isin(
            pd.MultiIndex.from_arrays([control.ticker, control.origin])
        )
        assert np.array_equal(control.y, v3.y[same])


# --- Forecast (spec §3.5, §6) -------------------------------------------------------


class StandardNormal:
    """A booster that returns standard normal quantiles."""

    def inplace_predict(self, x):
        return Z[None, :]


def test_forecast_with_gaussian_boosters_equals_cc60_earn(tmp_path, pool) -> None:
    m = model(tmp_path)
    m._boosters = [StandardNormal()] * H
    cc60 = MODELS["cc60-earn"]()
    frame = pool["JJSF"]
    asof = earnings_asof(frame)
    compared = 0
    for origin in origins_of(frame)[::7]:
        history = frame.loc[:origin]
        mine, theirs = m.predict(history, H), cc60.predict(history, H)
        w = asof.loc[origin, [f"w{h}" for h in range(1, H + 1)]].to_numpy()
        sure = (w == 0) | (w == 1)  # where cc60-earn's mixture is one Gaussian
        assert np.allclose(mine[sure], theirs[sure], rtol=1e-12)
        compared += sure.sum()
    assert compared > 50


def test_forecasts_are_positive_prices_for_every_horizon(tmp_path, pool) -> None:
    df = forecasts(model(tmp_path), pool)
    q = np.stack(df["quantiles"])
    assert q.shape == (len(df), len(QUANTILES)) and (q > 0).all()
    assert set(df["horizon"]) == set(range(1, H + 1))


def test_fit_records_rows_drops_and_jump_gain(tmp_path, pool) -> None:
    histories = cut(pool)
    m = model(tmp_path)
    m.fit_pooled(histories)
    directory, _ = m.cache_entry(histories)
    assert directory.parent.name == "xgboost-earn-v1"
    record = json.loads((directory / RECORD).read_text())
    assert record["features"][-2:] == list(JUMP_FEATURES)
    assert set(record["rows_dropped"]) == {str(h) for h in range(1, H + 1)}
    assert (
        record["rows_dropped"]["1"]
        == earn_rows(
            histories, 1, {t: earnings_asof(f) for t, f in histories.items()}
        ).dropped
    )
    assert m._boosters[0].feature_names == record["features"]
    gain = m.group_gain()
    assert list(gain) == [*xgb.FEATURE_GROUPS, "jump"]
    # A fresh model finds the fit by its key.
    assert model(tmp_path).load_cached(histories)


def test_cached_apart_from_xgboost_v3(tmp_path, pool) -> None:
    histories = cut(pool)
    earn_dir, earn_key = model(tmp_path).cache_entry(histories)
    v3_dir, v3_key = model(tmp_path, XGBoostForecaster).cache_entry(histories)
    rows_dir, rows_key = model(tmp_path, XGBoostV3RowsInner).cache_entry(histories)
    assert len({earn_key, v3_key, rows_key}) == 3
    assert len({earn_dir.parent, v3_dir.parent, rows_dir.parent}) == 3


def test_xgboost_v3_records_no_row_rule(tmp_path, pool) -> None:
    histories = cut(pool)
    m = model(tmp_path, XGBoostForecaster)
    m.fit_pooled(histories)
    record = json.loads((m.cache_entry(histories)[0] / RECORD).read_text())
    assert "rows_dropped" not in record


def test_future_rows_reach_no_earlier_forecast(tmp_path, pool) -> None:
    origins = origins_of(pool["NVDA"])
    at = origins[len(origins) // 2]
    rng = np.random.default_rng(3)
    poisoned = {}
    for t, f in pool.items():
        f = f.copy()
        after = f.index > at
        f.loc[after, "close"] *= rng.uniform(0.8, 1.25, after.sum())
        f.loc[after, "earn_since"] = rng.integers(0, 70, after.sum())
        f.loc[after, "earn_next"] = rng.integers(0, 70, after.sum())
        poisoned[t] = f
    clean = forecasts(model(tmp_path / "clean"), pool)
    dirty = forecasts(model(tmp_path / "dirty"), poisoned)
    before = clean["origin_date"] <= at
    q_clean, q_dirty = np.stack(clean["quantiles"]), np.stack(dirty["quantiles"])
    assert np.array_equal(q_clean[before], q_dirty[before])
    assert not np.array_equal(q_clean[~before], q_dirty[~before])


def test_predict_refuses_without_cc60_earns_minimum(tmp_path, pool) -> None:
    m = model(tmp_path)
    m._boosters = [StandardNormal()] * H
    frame = pool["NVDA"]
    first = earnings_asof(frame).notna().all(axis=1).to_numpy().argmax()
    with pytest.raises(ValueError, match="needs"):
        m.predict(frame.iloc[:first], H)
    assert np.isfinite(m.predict(frame.iloc[: first + 1], H)).all()


# --- Inner check diagnostic -----------------------------------------------------------


def test_leaf_cover_summarizes_the_trees(tmp_path, pool) -> None:
    histories = cut(pool)
    rows = earn_rows(histories, 1, {t: earnings_asof(f) for t, f in histories.items()})
    booster = xgb.train_booster(rows, TINY)
    mask = rows.x[:, rows.features.index("earn_w")] > 0
    out = leaf_cover(booster, rows, mask)
    assert out["trees"] == TINY.rounds * len(QUANTILES)
    assert out["masked_rows"] == int(mask.sum()) > 0
    assert 0 < out["cover_per_row"]["min"] <= out["cover_per_row"]["max"]
    assert 1 <= out["leaves_reached_by_masked_rows"]["mean"] <= 4  # depth 2
    assert 0 < out["masked_share_of_those_leaves"]["max"] <= 1
