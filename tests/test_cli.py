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
