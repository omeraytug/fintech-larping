from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from fintech_larper import tracking
from fintech_larper.config import Settings
from fintech_larper.data.ingest import normalize_history
from fintech_larper.evaluation.report import attach_actuals, build_report
from fintech_larper.models.baselines import DriftForecaster, NaiveForecaster
from fintech_larper.tracking import (
    MlflowTracker,
    flatten,
    get_tracker,
    report_metrics,
    track_report,
)
from tests.factories import (
    RecordingTracker,
    in_memory_forecasts,
    raw_yfinance_history,
)

TRAIN_END, EVAL_END = date(2024, 3, 28), date(2024, 6, 28)


@pytest.fixture(scope="module")
def report():
    bars = pd.concat(
        [
            normalize_history(
                raw_yfinance_history(date(2024, 1, 2), date(2024, 7, 1), seed=i), t
            )
            for i, t in enumerate(["AAA", "BBB"])
        ],
        ignore_index=True,
    )
    fc = in_memory_forecasts(
        bars, [NaiveForecaster, DriftForecaster], TRAIN_END, EVAL_END
    )
    return build_report(
        attach_actuals(fc, bars), "V1", models=["naive", "drift"], reps=20
    )


# --- Configuration -----------------------------------------------------------


def test_tracking_is_off_without_a_uri(monkeypatch) -> None:
    monkeypatch.setattr(tracking, "get_settings", lambda: Settings(_env_file=None))
    assert get_tracker() is None


def test_tracking_uri_from_settings(monkeypatch) -> None:
    settings = Settings(_env_file=None, mlflow_tracking_uri="http://localhost:5001")
    monkeypatch.setattr(tracking, "get_settings", lambda: settings)
    tracker = get_tracker()
    assert isinstance(tracker, MlflowTracker)
    assert tracker.uri == "http://localhost:5001"


def test_flatten_nested_config() -> None:
    assert flatten({"a": 1, "b": {"c": "x", "d": {"e": 2.5}}, "f": [1, 2]}) == {
        "a": "1",
        "b.c": "x",
        "b.d.e": "2.5",
        "f": "[1, 2]",
    }


# --- Report logging ----------------------------------------------------------


def test_report_metric_names(report) -> None:
    metrics = report_metrics(report, "drift")
    for h in ("h1", "h5", "h20", "h1-20"):
        for name in ("rel_mae", "rel_mae_lo", "rel_mae_hi", "rel_crps"):
            assert f"{name}/{h}" in metrics
        assert f"rel_mae/AAA/{h}" in metrics
        assert f"cover_95/{h}" in metrics
        assert f"winkler_80/{h}" in metrics
    assert not any("usd" in name for name in metrics)  # never aggregated
    assert all(isinstance(v, float) for v in metrics.values())


def test_naive_reports_relative_one(report) -> None:
    metrics = report_metrics(report, "naive")
    assert metrics["rel_mae/h1-20"] == pytest.approx(1.0)
    assert metrics["rel_crps_hi/h20"] == pytest.approx(1.0)


def test_track_report_logs_parent_and_child_runs(report, tmp_path) -> None:
    artifact = tmp_path / "report.txt"
    artifact.write_text("x")
    tracker = RecordingTracker()

    parent = track_report(
        tracker,
        report,
        [artifact],
        run_params={"baseline": "naive", "bootstrap": {"replicates": 20}},
        model_params={"drift": {"model_version": "1", "config": {"space": "log"}}},
        model_metrics={"drift": {"backtest.wall_seconds": 12.5}},
        tags={"git_sha": "abc"},
    )

    runs = tracker.runs
    assert runs[parent]["experiment"] == "V1-evaluation"
    assert runs[parent]["params"]["bootstrap.replicates"] == "20"
    assert runs[parent]["artifacts"] == [Path(artifact)]
    children = {r["name"]: r for r in runs.values() if r["parent"] == parent}
    assert set(children) == {"naive", "drift"}

    drift = children["drift"]
    assert drift["tags"] == {"git_sha": "abc", "input_version": "V1", "model": "drift"}
    assert drift["params"]["config.space"] == "log"
    assert drift["metrics"]["backtest.wall_seconds"] == {0: 12.5}
    by_year = drift["metrics"]["rel_mae_by_year"]
    assert set(by_year) == set(report.by_year.loc["mae"].index)
    assert all(r["status"] == "FINISHED" for r in runs.values())


def test_track_report_marks_parent_failed_on_error(report, tmp_path) -> None:
    class Broken(RecordingTracker):
        def log_metrics(self, run_id, metrics, step=0):
            raise RuntimeError("server went away")

    tracker = Broken()
    with pytest.raises(RuntimeError):
        track_report(tracker, report, [], {}, {})
    parent = next(r for r in tracker.runs.values() if r["parent"] is None)
    assert parent["status"] == "FAILED"
