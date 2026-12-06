from datetime import date

import pandas as pd
import pytest

from fintech_larper.data.ingest import normalize_history
from fintech_larper.evaluation.metrics import QUANTILE_COLUMNS
from fintech_larper.evaluation.report import (
    attach_actuals,
    build_report,
    format_report,
    save_report,
)
from fintech_larper.evaluation.runner import generate_forecasts, stock_frame
from fintech_larper.evaluation.walk_forward import forecast_origins
from fintech_larper.models.baselines import DriftForecaster, NaiveForecaster
from tests.factories import raw_yfinance_history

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
    """What `load_forecasts` returns, generated in memory instead of the DB."""
    frames = []
    for cls in (NaiveForecaster, DriftForecaster):
        for ticker in TICKERS:
            frame = stock_frame(bars, ticker, "V1")
            origins = forecast_origins(frame.index, TRAIN_END, EVAL_END)
            df, _ = generate_forecasts(cls(), frame, origins)
            q = pd.DataFrame(df.pop("quantiles").tolist(), columns=QUANTILE_COLUMNS)
            frames.append(
                pd.concat([df, q], axis=1).assign(model=cls.name, ticker=ticker)
            )
    return pd.concat(frames, ignore_index=True)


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
