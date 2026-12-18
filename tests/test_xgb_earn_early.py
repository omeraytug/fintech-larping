"""xgboost-earn-early (docs/XGBOOST_EARN_EARLY_SPEC.md): the relaxed as-of
quantities, the early quiet rows and their target, the row counts per part,
the forecast path shared with xgboost-earn, the cache, and leakage. Real
xgboost with tiny settings."""

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from fintech_larper.config import MAX_HORIZON, SYMBOLS
from fintech_larper.evaluation.runner import generate_forecasts
from fintech_larper.evaluation.walk_forward import forecast_origins
from fintech_larper.models import MODELS, xgb
from fintech_larper.models.xgb import RECORD, TreeSettings
from fintech_larper.models.xgb_earn import (
    EARLY_MIN_EVENTS,
    JUMP_FEATURES,
    XGBoostEarnEarlyForecaster,
    XGBoostEarnEarlyInner,
    XGBoostEarnForecaster,
    add_early_quiet,
    earn_examples,
    earn_rows,
    earnings_asof,
)
from tests.factories import stock_frame

H = MAX_HORIZON
TINY = TreeSettings(max_depth=2, min_child_weight=5, rounds=5)
TRAIN_END, EVAL_END = date(2024, 4, 30), date(2024, 7, 31)


@pytest.fixture(scope="module")
def pool() -> dict[str, pd.DataFrame]:
    """Releases from 2021: one past estimate error well before eight, and
    eight well before the training cut."""
    return {
        t: stock_frame(date(2021, 1, 4), date(2024, 9, 1), seed=i, input_version="V3")
        for i, t in enumerate(SYMBOLS)
    }


def model(tmp_path, cls=XGBoostEarnEarlyForecaster, **kwargs):
    kwargs.setdefault("settings", TINY)
    return cls(models_dir=tmp_path, **kwargs)


def cut(pool, end=TRAIN_END) -> dict[str, pd.DataFrame]:
    return {t: f.loc[: pd.Timestamp(end)] for t, f in pool.items()}


def tables(histories, min_events=None):
    if min_events is None:
        return {t: earnings_asof(f) for t, f in histories.items()}
    return {t: earnings_asof(f, min_events) for t, f in histories.items()}


def moves(frame: pd.DataFrame, h: int) -> pd.Series:
    log_c = 100 * np.log(frame["close"])
    return log_c.shift(-h) - log_c


# --- Registration and configuration ----------------------------------------------


def test_registered_as_a_variant_of_xgboost_earn(tmp_path) -> None:
    cls = MODELS["xgboost-earn-early"]
    assert cls is XGBoostEarnEarlyForecaster
    assert issubclass(cls, XGBoostEarnForecaster)
    assert (cls.pooled, cls.refit_every, cls.version) == (True, 20, "1")
    assert XGBoostEarnEarlyInner.refit_every is None
    config = model(tmp_path).config()
    assert config["early_min_events"] == EARLY_MIN_EVENTS == 1
    assert config["min_events"] == 8
    assert config["target"] == "100*ln(P[t+h]/P[t]) / sqrt(V[t,h])"


# --- Relaxed as-of quantities (spec §3.1) -----------------------------------------


def test_relaxed_asof_equals_cc60_earns_where_it_has_its_minimum(pool) -> None:
    frame = pool["XOM"]
    strict, relaxed = earnings_asof(frame), earnings_asof(frame, EARLY_MIN_EVENTS)
    full = strict.notna().all(axis=1)
    assert relaxed[full].equals(strict[full])
    earlier = relaxed.notna().all(axis=1) & ~full
    assert earlier.any()
    assert relaxed.index[earlier].max() < strict.index[full].min()
    assert (strict["var_c"].isna() == relaxed["var_c"].isna()).all()


def test_relaxed_minimum_must_be_positive(pool) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        earnings_asof(pool["XOM"], 0)


def test_relaxed_asof_ignores_every_later_row(pool) -> None:
    frame = pool["FDS"]
    relaxed = earnings_asof(frame, EARLY_MIN_EVENTS)
    i = int(np.flatnonzero(relaxed.notna().all(axis=1))[0]) + 30
    changed = frame.copy()
    after = changed.index > changed.index[i]
    rng = np.random.default_rng(7)
    for column in ("open", "high", "low", "close"):
        changed.loc[after, column] *= rng.uniform(0.7, 1.4, after.sum())
    changed.loc[after, "earn_since"] = rng.integers(0, 70, after.sum())
    changed.loc[after, "earn_next"] = rng.integers(0, 70, after.sum())
    changed.iloc[i + 1, changed.columns.get_loc("earn_since")] = 0
    before = relaxed.iloc[: i + 1]
    assert earnings_asof(changed, EARLY_MIN_EVENTS).iloc[: i + 1].equals(before)
    # So a row's inclusion and features do not move either (spec §7).
    for h in (1, 20):
        mine = add_early_quiet(
            earn_examples(frame, h, earnings_asof(frame)), frame, h, relaxed
        )
        theirs = add_early_quiet(
            earn_examples(changed, h, earnings_asof(changed)),
            changed,
            h,
            earnings_asof(changed, EARLY_MIN_EVENTS),
        )
        columns = ["quiet", "usable", "earn_w", "earn_size"]
        upto = mine.index <= frame.index[i]
        assert mine.loc[upto, columns].equals(theirs.loc[upto, columns])
        assert mine.loc[upto, "quiet"].any()


# --- Training rows (spec §3.1–§3.4) -------------------------------------------------


@pytest.mark.parametrize("h", [1, 5, 20])
def test_early_quiet_rows_and_their_target(pool, h) -> None:
    frame = pool["HAE"]
    strict, relaxed = earnings_asof(frame), earnings_asof(frame, EARLY_MIN_EVENTS)
    table = add_early_quiet(earn_examples(frame, h, strict), frame, h, relaxed)
    table = table[table["y_sigma"].notna()]
    quiet = table[table["quiet"]]
    assert len(quiet) > 0
    assert not (table["quiet"] & table["usable"]).any()
    a = relaxed.loc[quiet.index]
    assert (a[f"w{h}"] == 0).all()
    assert (quiet["earn_w"] == 0).all()
    assert np.allclose(quiet["earn_size"], np.log(a["jump"] / a["var_c"]))
    # The scale is the cleaned volatility alone: σᶜ·√h.
    move = moves(frame, h).loc[quiet.index]
    assert np.allclose(quiet["y"] * np.sqrt(h * a["var_c"]), move)
    # Every quiet row is one cc60-earn refuses, before its first usable row.
    assert quiet.index.max() < table.index[table["usable"]].min()
    # Early rows that may hold a release are still dropped.
    may = ~table["usable"] & relaxed.reindex(table.index)[f"w{h}"].gt(0)
    assert may.any() and not table.loc[may, "quiet"].any()


def test_training_rows_add_the_quiet_rows_to_xgboost_earns(pool) -> None:
    histories = cut(pool)
    strict, relaxed = tables(histories), tables(histories, EARLY_MIN_EVENTS)
    for h in (1, 20):
        base = earn_rows(histories, h, strict)
        rows = earn_rows(histories, h, strict, early=relaxed)
        v3 = xgb.pooled_rows(histories, h)
        assert rows.features == base.features == v3.features + JUMP_FEATURES
        assert np.isfinite(rows.x).all() and np.isfinite(rows.y).all()
        kept, all_rows = rows.counts(), v3.counts()
        for t in SYMBOLS:
            assert rows.parts["cc60-earn"][t] == base.counts()[t]
            assert rows.parts["early_quiet"][t] > 0
            assert kept[t] == base.counts()[t] + rows.parts["early_quiet"][t]
            assert kept[t] + rows.dropped[t] == all_rows[t]
        # xgboost-earn's rows are unchanged.
        mine = pd.MultiIndex.from_arrays([rows.ticker, rows.origin])
        theirs = pd.MultiIndex.from_arrays([base.ticker, base.origin])
        same = mine.isin(theirs)
        assert same.sum() == len(base)
        assert np.array_equal(rows.x[same], base.x)
        assert np.array_equal(rows.y[same], base.y)
        assert (rows.x[~same, rows.features.index("earn_w")] == 0).all()
        assert base.parts is None


def test_early_rows_need_the_earn_target(pool) -> None:
    histories = cut(pool)
    with pytest.raises(ValueError, match="earn target"):
        earn_rows(
            histories,
            1,
            tables(histories),
            target="sigma",
            early=tables(histories, EARLY_MIN_EVENTS),
        )


# --- Fit, cache and forecast (spec §2, §7, §8) ----------------------------------


def test_fit_records_the_rows_of_each_part(tmp_path, pool) -> None:
    histories = cut(pool)
    m = model(tmp_path)
    m.fit_pooled(histories)
    directory, _ = m.cache_entry(histories)
    assert directory.parent.name == "xgboost-earn-early-v1"
    record = json.loads((directory / RECORD).read_text())
    assert set(record["rows_by_part"]) == {str(h) for h in range(1, H + 1)}
    rows = earn_rows(
        histories, 1, tables(histories), early=tables(histories, EARLY_MIN_EVENTS)
    )
    assert record["rows_by_part"]["1"] == rows.parts
    assert record["rows_dropped"]["1"] == rows.dropped
    assert record["rows"]["1"] == rows.counts()
    assert list(m.group_gain()) == [*xgb.FEATURE_GROUPS, "jump"]
    assert model(tmp_path).load_cached(histories)


def test_xgboost_earn_records_no_parts(tmp_path, pool) -> None:
    histories = cut(pool)
    m = model(tmp_path, XGBoostEarnForecaster)
    m.fit_pooled(histories)
    record = json.loads((m.cache_entry(histories)[0] / RECORD).read_text())
    assert "rows_by_part" not in record and "rows_dropped" in record


def test_cached_apart_from_xgboost_earn(tmp_path, pool) -> None:
    histories = cut(pool)
    early_dir, early_key = model(tmp_path).cache_entry(histories)
    earn_dir, earn_key = model(tmp_path, XGBoostEarnForecaster).cache_entry(histories)
    assert early_key != earn_key and early_dir.parent != earn_dir.parent


def test_predict_is_xgboost_earns_with_the_same_boosters(tmp_path, pool) -> None:
    histories = cut(pool)
    earn = model(tmp_path, XGBoostEarnForecaster)
    earn.fit_pooled(histories)
    early = model(tmp_path)
    early._boosters = earn._boosters
    frame = pool["JJSF"]
    origins = forecast_origins(frame.index, TRAIN_END, EVAL_END, H)
    for origin in origins[::9]:
        history = frame.loc[:origin]
        assert np.array_equal(early.predict(history, H), earn.predict(history, H))


def test_future_rows_reach_no_earlier_forecast(tmp_path, pool) -> None:
    origins = forecast_origins(pool["NVDA"].index, TRAIN_END, EVAL_END, H)
    at = origins[len(origins) // 2]
    rng = np.random.default_rng(11)
    poisoned = {}
    for t, f in pool.items():
        f = f.copy()
        after = f.index > at
        f.loc[after, "close"] *= rng.uniform(0.8, 1.25, after.sum())
        f.loc[after, "earn_since"] = rng.integers(0, 70, after.sum())
        f.loc[after, "earn_next"] = rng.integers(0, 70, after.sum())
        poisoned[t] = f

    def run(m, frames):
        df, _ = generate_forecasts(m, frames["NVDA"], origins, pool=frames)
        return df

    clean = run(model(tmp_path / "clean"), pool)
    dirty = run(model(tmp_path / "dirty"), poisoned)
    before = clean["origin_date"] <= at
    q_clean, q_dirty = np.stack(clean["quantiles"]), np.stack(dirty["quantiles"])
    assert np.array_equal(q_clean[before], q_dirty[before])
    assert not np.array_equal(q_clean[~before], q_dirty[~before])
