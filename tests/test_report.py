from datetime import date

import numpy as np
import pandas as pd
import pytest

from fintech_larper.data.ingest import normalize_history
from fintech_larper.evaluation.metrics import score
from fintech_larper.evaluation.report import (
    WINDOWS,
    attach_actuals,
    build_report,
    cost_table,
    earnings_in_window,
    format_report,
    relative_by_earnings_window,
    save_report,
)
from fintech_larper.models.baselines import DriftForecaster, NaiveForecaster
from tests.factories import in_memory_forecasts, raw_yfinance_history

TICKERS = ["AAA", "BBB"]
TRAIN_END, EVAL_END = date(2024, 3, 28), date(2024, 6, 28)


@pytest.fixture(scope="module")
def bars() -> pd.DataFrame:
    return pd.concat(
        [
            normalize_history(
                raw_yfinance_history(date(2024, 1, 2), date(2024, 7, 1), seed=i), t
            )
            for i, t in enumerate(TICKERS)
        ],
        ignore_index=True,
    )


@pytest.fixture(scope="module")
def forecasts(bars) -> pd.DataFrame:
    return in_memory_forecasts(
        bars, [NaiveForecaster, DriftForecaster], TRAIN_END, EVAL_END
    )


@pytest.fixture(scope="module")
def report(forecasts, bars):
    return build_report(
        attach_actuals(forecasts, bars), "V1", models=["naive", "drift"], reps=50
    )


def test_attach_actuals(forecasts, bars) -> None:
    df = attach_actuals(forecasts, bars)
    naive = df[df["model"] == "naive"]
    # The naive point forecast is the close at the origin.
    assert naive["point"].to_numpy() == pytest.approx(naive["origin_close"].to_numpy())
    one = df.iloc[0]
    expected = bars[
        (bars["ticker"] == one["ticker"]) & (bars["session_date"] == one["target_date"])
    ]["close"]
    assert one["actual"] == pytest.approx(expected.item())


def test_attach_actuals_rejects_unknown_dates(forecasts, bars) -> None:
    truncated = bars[bars["session_date"] < "2024-06-01"]
    with pytest.raises(ValueError, match="no matching close"):
        attach_actuals(forecasts, truncated)


def test_naive_is_exactly_one_against_itself(report) -> None:
    naive = report.skill[report.skill["model"] == "naive"]
    assert naive[["estimate", "lo", "hi"]].to_numpy() == pytest.approx(1.0)


def test_report_covers_every_model_ticker_and_horizon(report) -> None:
    # 2 models × (2 tickers + ALL) × (20 horizons + all) × 2 metrics
    assert len(report.skill) == 2 * 3 * 21 * 2
    assert set(report.summary.index.get_level_values("ticker")) == set(TICKERS)
    assert list(report.by_year.columns) == ["drift", "naive"]


def test_format_and_save(report, tmp_path) -> None:
    text = format_report(report)
    for heading in ("Relative MAE", "Relative CRPS", "Calibration", "target year"):
        assert heading in text
    assert "drift" in text
    written = save_report(report, tmp_path)
    assert {p.name for p in written} == {
        "summary.csv",
        "relative_skill.csv",
        "by_year.csv",
        "report.txt",
    }
    assert all(p.stat().st_size > 0 for p in written)


def test_baseline_must_be_reported(forecasts, bars) -> None:
    with pytest.raises(ValueError, match="baseline"):
        build_report(attach_actuals(forecasts, bars), "V1", models=["drift"])


def test_cost_table_is_printed_and_saved(report, tmp_path) -> None:
    from dataclasses import replace

    runs = {
        "naive": {
            "id": 1,
            "forecasts_written": 100,
            "fits": 2,
            "wall_seconds": 1.25,
            "hardware": "cpu box",
        },
        "drift": None,  # no backtest recorded: left out
    }
    with_cost = replace(report, cost=cost_table(runs, {"naive": 100}))
    assert list(with_cost.cost.index) == ["naive"]
    assert bool(with_cost.cost.loc["naive", "complete"])
    text = format_report(with_cost)
    assert "== Cost" in text and "naive: cpu box" in text
    written = save_report(with_cost, tmp_path)
    assert "cost.csv" in {p.name for p in written}


def test_cost_of_a_resumed_run_is_flagged_incomplete() -> None:
    run = {"id": 7, "forecasts_written": 40, "fits": 1, "wall_seconds": 2.0}
    table = cost_table({"m": run | {"hardware": "x"}}, {"m": 100})
    assert not bool(table.loc["m", "complete"])


def test_pull_diagnostic_is_printed_and_saved(
    report, forecasts, bars, tmp_path
) -> None:
    from dataclasses import replace

    from fintech_larper.evaluation.pull import pull_table

    joined = attach_actuals(forecasts, bars)
    with_pull = replace(report, pull=pull_table(joined, bars, reps=20))
    text = format_report(with_pull)
    assert "== Pull toward the 40-session mean" in text and "realized" in text
    written = save_report(with_pull, tmp_path)
    assert "pull.csv" in {p.name for p in written}


def test_period_is_shown_in_the_header(report) -> None:
    from dataclasses import replace

    assert "origins from 2024-07-01" in format_report(
        replace(report, origins_from="2024-07-01")
    )


def test_comparison_sources_label_a_baseline_from_another_input_version() -> None:
    from fintech_larper.evaluation.report import comparison_sources

    assert comparison_sources(["drift", "naive"], "naive", "V1") == {
        "naive": ("naive", "V1"),
        "drift": ("drift", "V1"),
    }
    assert comparison_sources(["xgboost"], "xgboost", "V2", "V2") == {
        "xgboost": ("xgboost", "V2")
    }
    sources = comparison_sources(["xgboost", "naive-vol60"], "xgboost", "V2", "V1")
    assert sources == {
        "xgboost@V1": ("xgboost", "V1"),
        "xgboost": ("xgboost", "V2"),
        "naive-vol60": ("naive-vol60", "V2"),
    }
    assert next(iter(sources)) == "xgboost@V1"  # the baseline comes first


# --- Earnings windows (V3 spec §4) ---------------------------------------------


@pytest.fixture(scope="module")
def earnings(bars) -> pd.DataFrame:
    sessions = pd.DatetimeIndex(sorted(bars["session_date"].unique()))
    return pd.DataFrame(
        {
            "ticker": ["AAA", "AAA", "BBB"],
            "session_date": sessions[[70, 100, 85]],
        }
    )


def test_earnings_in_window_is_origin_exclusive_target_inclusive() -> None:
    events = pd.DataFrame(
        {"ticker": ["A", "B"], "session_date": pd.to_datetime(["2024-05-10"] * 2)}
    )
    fc = pd.DataFrame(
        {
            "ticker": ["A", "A", "A", "B", "C"],
            "origin_date": pd.to_datetime(
                ["2024-05-09", "2024-05-10", "2024-05-01", "2024-05-08", "2024-05-08"]
            ),
            "target_date": pd.to_datetime(
                ["2024-05-10", "2024-05-13", "2024-05-09", "2024-05-14", "2024-05-14"]
            ),
        }
    )
    assert earnings_in_window(fc, events).tolist() == [True, False, False, True, False]


def test_relative_crps_by_earnings_window(forecasts, bars, earnings) -> None:
    scored = score(attach_actuals(forecasts, bars))
    naive = scored[scored["model"] == "naive"]
    inside = earnings_in_window(naive, earnings)
    worse = naive.assign(
        model="worse", crps=np.where(inside, 2 * naive["crps"], naive["crps"])
    )
    table = relative_by_earnings_window(
        pd.concat([naive, worse]), earnings, "naive", reps=50
    )
    assert set(table["model"]) == {"worse"}
    with_release = table[table["window"] == WINDOWS[True]]
    without = table[table["window"] == WINDOWS[False]]
    assert np.allclose(with_release[["estimate", "lo", "hi"]], 2)
    assert np.allclose(without[["estimate", "lo", "hi"]], 1)
    # h1–20 pools every horizon's forecasts of the group.
    pooled = with_release.set_index("horizon").loc[0, "share"]
    assert pooled == pytest.approx(inside.mean())


def test_earnings_windows_are_printed_and_saved(forecasts, bars, earnings, tmp_path):
    report = build_report(
        attach_actuals(forecasts, bars),
        "V3",
        models=["naive", "drift"],
        reps=50,
        earnings=earnings,
    )
    text = format_report(report)
    assert "Relative CRPS by earnings window" in text
    assert "with release" in text and "without release" in text
    written = save_report(report, tmp_path)
    assert tmp_path / "earnings_windows.csv" in written
