"""Experiment tracking with MLflow (M6).

Tracking is opt-in: it is on when `MLFLOW_TRACKING_URI` is set (in `.env` or
the environment) and off otherwise, so tests and CI never need a server.

The database stays the source of truth (forecasts, `backtest_runs`); MLflow
is where runs are browsed and compared. Two experiments per input version:

- `<V>-backtest`: one run per model per `backtest` command, with params,
  per-ticker progress, and cost (wall time, fits, hardware).
- `<V>-evaluation`: one parent run per `report` command (report tables as
  artifacts) with one child run per model holding its metrics. Select the
  child runs in the UI to compare models.

All MLflow calls go through the small `Tracker` protocol, so the rest of the
code can be tested with an in-memory recorder.
"""

import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from fintech_larper.config import get_settings
from fintech_larper.evaluation.bootstrap import ALL_TICKERS
from fintech_larper.evaluation.report import (
    REPORT_HORIZONS,
    Report,
    across_stocks,
    horizon_label,
)


class Tracker(Protocol):
    def start_run(
        self,
        experiment: str,
        name: str,
        tags: Mapping[str, str] | None = None,
        parent_run_id: str | None = None,
    ) -> str: ...

    def log_params(self, run_id: str, params: Mapping[str, Any]) -> None: ...

    def log_metrics(
        self, run_id: str, metrics: Mapping[str, float], step: int = 0
    ) -> None: ...

    def log_artifacts(self, run_id: str, paths: Sequence[Path]) -> None: ...

    def end_run(self, run_id: str, status: str = "FINISHED") -> None: ...


class MlflowTracker:
    """`Tracker` backed by an MLflow tracking server."""

    def __init__(self, tracking_uri: str) -> None:
        from mlflow.tracking import MlflowClient  # heavy import; only when on

        self.uri = tracking_uri
        self.client = MlflowClient(tracking_uri=tracking_uri)

    def _experiment_id(self, name: str) -> str:
        experiment = self.client.get_experiment_by_name(name)
        if experiment is not None:
            return experiment.experiment_id
        return self.client.create_experiment(name)

    def start_run(self, experiment, name, tags=None, parent_run_id=None) -> str:
        tags = dict(tags or {})
        if parent_run_id:
            tags["mlflow.parentRunId"] = parent_run_id
        run = self.client.create_run(
            self._experiment_id(experiment), run_name=name, tags=tags
        )
        return run.info.run_id

    # MLflow's per-request limits for log_batch.
    PARAMS_PER_BATCH, METRICS_PER_BATCH = 100, 1000

    def log_params(self, run_id, params) -> None:
        from mlflow.entities import Param

        batch = [Param(k, str(v)) for k, v in params.items()]
        for i in range(0, len(batch), self.PARAMS_PER_BATCH):
            self.client.log_batch(run_id, params=batch[i : i + self.PARAMS_PER_BATCH])

    def log_metrics(self, run_id, metrics, step=0) -> None:
        from mlflow.entities import Metric

        now = int(time.time() * 1000)
        batch = [Metric(k, float(v), now, step) for k, v in metrics.items()]
        for i in range(0, len(batch), self.METRICS_PER_BATCH):
            self.client.log_batch(run_id, metrics=batch[i : i + self.METRICS_PER_BATCH])

    def log_artifacts(self, run_id, paths) -> None:
        for path in paths:
            self.client.log_artifact(run_id, str(path))

    def end_run(self, run_id, status="FINISHED") -> None:
        self.client.set_terminated(run_id, status)


def get_tracker(tracking_uri: str | None = None) -> Tracker | None:
    """An MLflow tracker if a tracking URI is configured, else None."""
    uri = tracking_uri or get_settings().mlflow_tracking_uri
    return MlflowTracker(uri) if uri else None


def flatten(params: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
    """Nested config -> flat MLflow params: {"a": {"b": 1}} -> {"a.b": "1"}."""
    flat: dict[str, str] = {}
    for key, value in params.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat |= flatten(value, f"{name}.")
        elif isinstance(value, (list, tuple)):
            flat[name] = json.dumps(list(value))
        else:
            flat[name] = str(value)
    return flat


# --- Experiment names --------------------------------------------------------


def backtest_experiment(input_version: str) -> str:
    return f"{input_version}-backtest"


def evaluation_experiment(input_version: str) -> str:
    return f"{input_version}-evaluation"


# --- Evaluation metrics ------------------------------------------------------

# Across-stock means logged per model (log space; $ metrics never aggregate).
ACROSS_STOCK_METRICS = (
    "mae",
    "rmse",
    "bias",
    "crps",
    "cover_50",
    "cover_80",
    "cover_90",
    "cover_95",
    "below_lo95",
    "above_hi95",
    "width_80",
    "width_95",
    "winkler_80",
    "winkler_95",
)


def report_metrics(report: Report, model: str) -> dict[str, float]:
    """One model's report numbers as flat MLflow metric names.

    `rel_mae/h1` and `rel_mae_lo/h1` / `rel_mae_hi/h1` (95% interval) are the
    geometric mean across stocks; `rel_mae/NVDA/h1` is per stock; `mae/h1`,
    `cover_95/h1`, ... are means across stocks. Horizon `h1-20` averages
    over all horizons.
    """
    metrics: dict[str, float] = {}
    skill = report.skill[
        (report.skill["model"] == model) & report.skill["horizon"].isin(REPORT_HORIZONS)
    ]
    for row in skill.itertuples(index=False):
        h = horizon_label(row.horizon)
        name = f"rel_{row.metric}"
        if row.ticker == ALL_TICKERS:
            metrics[f"{name}/{h}"] = row.estimate
            metrics[f"{name}_lo/{h}"] = row.lo
            metrics[f"{name}_hi/{h}"] = row.hi
        else:
            metrics[f"{name}/{row.ticker}/{h}"] = row.estimate

    table = across_stocks(report).loc[model]
    for h, values in table.iterrows():
        for col in ACROSS_STOCK_METRICS:
            metrics[f"{col}/{h}"] = values[col]
    return metrics


def track_report(
    tracker: Tracker,
    report: Report,
    artifacts: Sequence[Path],
    run_params: Mapping[str, Any],
    model_params: Mapping[str, Mapping[str, Any]],
    model_metrics: Mapping[str, Mapping[str, float]] | None = None,
    tags: Mapping[str, str] | None = None,
) -> str:
    """Log a report: a parent run with the tables, one child run per model.

    `model_params[model]` holds what describes how the forecasts were made
    (version, config, hardware, ...) and `model_metrics[model]` any extra
    numbers such as backtest cost; `run_params` describes the evaluation
    itself (baseline, bootstrap settings, snapshot). Returns the parent run id.
    """
    experiment = evaluation_experiment(report.input_version)
    tags = dict(tags or {}) | {"input_version": report.input_version}
    name = f"report: {', '.join(report.models)}"
    if report.origins_from:
        name += f" (origins from {report.origins_from})"
    parent = tracker.start_run(experiment, name, tags=tags)
    try:
        tracker.log_params(parent, flatten(run_params))
        tracker.log_artifacts(parent, artifacts)
        for model in report.models:
            child = tracker.start_run(
                experiment, model, tags=tags | {"model": model}, parent_run_id=parent
            )
            tracker.log_params(child, flatten(model_params.get(model, {})))
            extra = (model_metrics or {}).get(model, {})
            tracker.log_metrics(child, report_metrics(report, model) | dict(extra))
            for metric, by_year in report.by_year.groupby(level="metric"):
                if model not in by_year:
                    continue
                for year, value in by_year[model].droplevel("metric").items():
                    tracker.log_metrics(
                        child, {f"rel_{metric}_by_year": value}, step=int(year)
                    )
            tracker.end_run(child)
    except Exception:
        tracker.end_run(parent, "FAILED")
        raise
    tracker.end_run(parent)
    return parent
