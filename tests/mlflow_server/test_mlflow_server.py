"""MlflowTracker against a real tracking server (`make mlflow-up`).

Checks the parts an in-memory fake cannot: the Postgres backend store, the
artifact proxy, and MLflow's validation of names and values.
Run with `make test-mlflow`.
"""

import uuid

import pytest

from fintech_larper.config import get_settings
from fintech_larper.tracking import MlflowTracker

pytestmark = pytest.mark.mlflow


@pytest.fixture(scope="module")
def tracker() -> MlflowTracker:
    uri = get_settings().mlflow_tracking_uri
    if not uri:
        pytest.fail("MLFLOW_TRACKING_URI is not set; see .env.example")
    return MlflowTracker(uri)


def test_round_trip(tracker: MlflowTracker, tmp_path) -> None:
    experiment = f"test-{uuid.uuid4().hex[:8]}"
    parent = tracker.start_run(experiment, "parent", tags={"kind": "test"})
    child = tracker.start_run(experiment, "child", parent_run_id=parent)

    params = {"config.space": "log", "tickers": '["NVDA"]'}
    params |= {f"bulk.p{i}": i for i in range(150)}  # > 100 per batch
    tracker.log_params(child, params)
    # Names as the report produces them, and more than one batch (> 1000).
    metrics = {"rel_mae/h1-20": 0.998, "rel_mae/NVDA/h1": 1.0}
    metrics |= {f"bulk/m{i}": float(i) for i in range(1200)}
    tracker.log_metrics(child, metrics)
    tracker.log_metrics(child, {"rel_mae_by_year": 0.99}, step=2023)
    artifact = tmp_path / "report.txt"
    artifact.write_text("hello")
    tracker.log_artifacts(parent, [artifact])
    tracker.end_run(child)
    tracker.end_run(parent, "FAILED")

    client = tracker.client
    run = client.get_run(child)
    assert run.data.tags["mlflow.parentRunId"] == parent
    assert run.data.params["config.space"] == "log"
    assert len([k for k in run.data.params if k.startswith("bulk.")]) == 150
    assert run.data.metrics["rel_mae/h1-20"] == pytest.approx(0.998)
    assert len([k for k in run.data.metrics if k.startswith("bulk/")]) == 1200
    history = client.get_metric_history(child, "rel_mae_by_year")
    assert [(m.step, m.value) for m in history] == [(2023, pytest.approx(0.99))]
    assert run.info.status == "FINISHED"
    assert client.get_run(parent).info.status == "FAILED"

    (listed,) = client.list_artifacts(parent)
    assert listed.path == "report.txt"
    path = client.download_artifacts(parent, "report.txt", str(tmp_path / "dl"))
    assert open(path).read() == "hello"

    client.delete_experiment(client.get_experiment_by_name(experiment).experiment_id)
