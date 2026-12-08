from fintech_larper import cli


def test_xgboost_validate_never_overwrites_its_record(tmp_path, capsys) -> None:
    out = tmp_path / "xgboost-validation.json"
    out.write_text('{"selected": "recorded"}')
    assert cli.main(["xgboost-validate", "--out", str(out), "--no-track"]) == 1
    assert out.read_text() == '{"selected": "recorded"}'
    assert "Move it away" in capsys.readouterr().err


def test_xgboost_inner_check_never_overwrites_its_record(tmp_path, capsys) -> None:
    out = tmp_path / "xgboost-inner-check.json"
    out.write_text("{}")
    assert cli.main(["xgboost-inner-check", "--out", str(out), "--no-track"]) == 1
    assert out.read_text() == "{}"
    assert "Move it away" in capsys.readouterr().err


def test_xgboost_inner_check_needs_two_different_versions(tmp_path, capsys) -> None:
    out = tmp_path / "check.json"
    args = ["xgboost-inner-check", "--input-versions", "V3", "V3", "--out", str(out)]
    assert cli.main([*args, "--no-track"]) == 2
    assert not out.exists()
    assert "two different input versions" in capsys.readouterr().err


class FakeTracker:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def start_run(self, experiment, run_name, tags):
        self.calls.append(("start", experiment, run_name, tags))
        return "run"

    def log_params(self, run, params):
        self.calls.append(("params", params))

    def log_metrics(self, run, metrics):
        self.calls.append(("metrics", metrics))

    def log_artifacts(self, run, paths):
        self.calls.append(("artifacts", paths))

    def end_run(self, run):
        self.calls.append(("end",))


def test_track_validation_logs_the_record_and_the_given_metrics(tmp_path) -> None:
    saved = {
        "git_sha": None,
        "hardware": "cpu",
        "snapshot_sha256": "abc",
        "selected": {"max_depth": 2, "rounds": 100},
        "train_rows": 10,
        "results": [],
    }
    path = tmp_path / "v.json"
    tracker = FakeTracker()
    cli._track_validation(tracker, "exp", "run", saved, path, {"m": 0.5})
    assert tracker.calls == [
        ("start", "exp", "run", {"git_sha": "unknown", "hardware": "cpu"}),
        (
            "params",
            {
                "snapshot_sha256": "abc",
                "selected.max_depth": "2",
                "selected.rounds": "100",
                "train_rows": "10",
            },
        ),
        ("metrics", {"m": 0.5}),
        ("artifacts", [path]),
        ("end",),
    ]


def test_snapshot_exports_every_dataset_and_reports_refusals(
    monkeypatch, tmp_path, capsys
) -> None:
    from datetime import date

    from fintech_larper.data import db, snapshot

    calls = []

    def fake_export(engine, out_dir, start, end, dataset):
        calls.append((dataset, start, end))
        if dataset == "bars":
            raise snapshot.SnapshotMismatchError("bars: never overwritten")
        return snapshot.SnapshotInfo(tmp_path / dataset, "abc", 1, written=True)

    monkeypatch.setattr(db, "get_engine", lambda: None)
    monkeypatch.setattr(snapshot, "export_snapshot", fake_export)

    assert cli.main(["snapshot", "--out-dir", str(tmp_path)]) == 1
    assert calls == [
        ("bars", date(2016, 1, 1), date(2026, 10, 2)),
        ("market", date(2016, 1, 1), date(2026, 10, 2)),
        ("earnings", date(2014, 1, 1), date(2026, 10, 2)),
    ]
    assert "never overwritten" in capsys.readouterr().err
