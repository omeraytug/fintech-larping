"""The report's read path: forecasts stored by `run_backtest` -> metrics."""

from datetime import date

import pandas as pd
import pytest
from sqlalchemy import Engine

from fintech_larper.data.ingest import normalize_history
from fintech_larper.evaluation.metrics import QUANTILE_COLUMNS
from fintech_larper.evaluation.report import (
    attach_actuals,
    build_report,
    comparison_sources,
    load_comparison,
    load_forecasts,
)
from fintech_larper.evaluation.runner import run_backtest
from fintech_larper.models.baselines import DriftForecaster, NaiveForecaster
from tests.factories import raw_yfinance_history

pytestmark = pytest.mark.integration

TICKERS = ["NVDA", "XOM"]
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


def store(engine: Engine, bars: pd.DataFrame) -> None:
    for cls in (NaiveForecaster, DriftForecaster):
        run_backtest(engine, cls, bars, "test-sha", "V1", TICKERS, TRAIN_END, EVAL_END)


def test_load_forecasts_round_trips_quantiles(engine: Engine, bars) -> None:
    store(engine, bars)
    df = load_forecasts(engine, {"naive": "1", "drift": "1"}, "V1", TICKERS)

    assert len(df) == 2 * len(TICKERS) * 44 * 20
    assert pd.api.types.is_datetime64_any_dtype(df["origin_date"])
    q = df[QUANTILE_COLUMNS].to_numpy()
    assert (q[:, 1:] >= q[:, :-1]).all()
    assert df["point"].to_numpy() == pytest.approx(df["q0.5"].to_numpy())


def test_load_forecasts_requires_stored_models(engine: Engine, bars) -> None:
    store(engine, bars)
    with pytest.raises(ValueError, match="arima"):
        load_forecasts(engine, {"naive": "1", "arima": "1"}, "V1", TICKERS)
    with pytest.raises(ValueError, match="drift"):
        load_forecasts(engine, {"drift": "999"}, "V1", TICKERS)


def test_report_from_stored_forecasts(engine: Engine, bars) -> None:
    store(engine, bars)
    df = load_forecasts(engine, {"naive": "1", "drift": "1"}, "V1", TICKERS)
    report = build_report(
        attach_actuals(df, bars), "V1", models=["naive", "drift"], reps=50
    )
    naive = report.skill[report.skill["model"] == "naive"]
    assert naive["estimate"].to_numpy() == pytest.approx(1.0)


def test_a_baseline_from_another_input_version(engine: Engine, bars) -> None:
    for version, cls in (
        ("V1", NaiveForecaster),
        ("V2", NaiveForecaster),
        ("V2", DriftForecaster),
    ):
        run_backtest(
            engine, cls, bars, "test-sha", version, TICKERS, TRAIN_END, EVAL_END
        )
    versions = {"naive": "1", "drift": "1"}

    same = load_comparison(
        engine, comparison_sources(["drift"], "naive", "V2"), versions
    )
    assert set(same["model"]) == {"naive", "drift"}

    sources = comparison_sources(["naive", "drift"], "naive", "V2", "V1")
    df = load_comparison(engine, sources, versions)
    n = len(TICKERS) * 44 * 20
    assert df.groupby("model").size().to_dict() == {
        "naive@V1": n,
        "naive": n,
        "drift": n,
    }
    report = build_report(
        attach_actuals(df, bars),
        "V2",
        baseline="naive@V1",
        models=list(sources),
        reps=50,
    )
    # Naive ignores volume: its V2 forecasts equal its V1 forecasts.
    naive = report.skill[report.skill["model"] == "naive"]
    assert naive["estimate"].to_numpy() == pytest.approx(1.0)
