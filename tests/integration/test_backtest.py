from datetime import date

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import Engine, func, select

from fintech_larper.config import QUANTILES
from fintech_larper.data.ingest import normalize_history
from fintech_larper.data.inputs import add_v3_columns
from fintech_larper.data.schema import backtest_runs, forecasts
from fintech_larper.evaluation.report import load_forecasts
from fintech_larper.evaluation.runner import latest_backtest, run_backtest
from fintech_larper.models.baselines import (
    ArimaForecaster,
    DriftForecaster,
    NaiveForecaster,
)
from fintech_larper.models.combination import QuantileAverage
from fintech_larper.models.kronos import KronosForecaster
from fintech_larper.models.timesfm import DECILES, TimesFM3Forecaster
from tests.factories import (
    RecordingTracker,
    earnings_sessions,
    market_frame,
    raw_yfinance_history,
)
from tests.test_kronos import FakeBackend as FakeKronosBackend
from tests.test_timesfm import FakeBackend

pytestmark = pytest.mark.integration

TICKERS = ["NVDA", "XOM"]
TRAIN_END, EVAL_END = date(2024, 3, 28), date(2024, 6, 28)


@pytest.fixture(scope="module")
def bars() -> pd.DataFrame:
    frames = [
        normalize_history(
            raw_yfinance_history(date(2024, 1, 2), date(2024, 7, 1), seed=i), t
        )
        for i, t in enumerate(TICKERS)
    ]
    return pd.concat(frames, ignore_index=True)


def backtest(engine: Engine, bars: pd.DataFrame, model=NaiveForecaster):
    return run_backtest(
        engine, model, bars, "test-sha", "V1", TICKERS, TRAIN_END, EVAL_END
    )


def count_forecasts(engine: Engine) -> int:
    with engine.connect() as conn:
        return conn.execute(select(func.count()).select_from(forecasts)).scalar_one()


def test_backtest_writes_every_origin_and_horizon(engine: Engine, bars) -> None:
    result = backtest(engine, bars)

    # Origins: 2024-03-28 ... the session 20 before 2024-06-28.
    per_ticker = result.forecasts_written // len(TICKERS)
    assert per_ticker % 20 == 0
    n_origins = per_ticker // 20
    assert n_origins == 44
    assert count_forecasts(engine) == result.forecasts_written

    with engine.connect() as conn:
        run = conn.execute(select(backtest_runs)).one()
    assert run.status == "succeeded"
    assert run.snapshot_sha256 == "test-sha"
    assert run.config["space"] == "log"
    assert run.forecasts_written == result.forecasts_written


def test_backtest_resumes_without_rewriting(engine: Engine, bars) -> None:
    first = backtest(engine, bars)
    second = backtest(engine, bars)

    assert second.forecasts_written == 0
    assert count_forecasts(engine) == first.forecasts_written
    with engine.connect() as conn:
        statuses = conn.execute(select(backtest_runs.c.status)).scalars().all()
    assert statuses == ["succeeded", "succeeded"]


def test_naive_point_equals_close_at_origin(engine: Engine, bars) -> None:
    backtest(engine, bars)
    stored = pd.read_sql(
        select(
            forecasts.c.ticker,
            forecasts.c.origin_date,
            forecasts.c.point,
            forecasts.c.quantiles,
        ),
        engine,
    )
    close = bars.assign(origin_date=bars["session_date"].dt.date)[
        ["ticker", "origin_date", "close"]
    ]
    merged = stored.merge(close, on=["ticker", "origin_date"])
    assert len(merged) == len(stored)
    assert merged["point"].to_numpy() == pytest.approx(merged["close"].to_numpy())
    assert set(stored["quantiles"].iloc[0]) == {
        "0.025",
        "0.05",
        "0.1",
        "0.25",
        "0.5",
        "0.75",
        "0.9",
        "0.95",
        "0.975",
    }


def test_arima_refits_on_schedule(engine: Engine, bars) -> None:
    result = backtest(engine, bars, ArimaForecaster)
    # 44 origins per ticker, refit every 20 -> 3 fits per ticker.
    assert result.fits == 3 * len(TICKERS)


def test_backtest_is_tracked(engine: Engine, bars) -> None:
    tracker = RecordingTracker()
    result = run_backtest(
        engine,
        NaiveForecaster,
        bars,
        "test-sha",
        "V1",
        TICKERS,
        TRAIN_END,
        EVAL_END,
        tracker=tracker,
    )

    (run,) = tracker.runs.values()
    assert run["experiment"] == "V1-backtest"
    assert run["status"] == "FINISHED"
    assert run["tags"]["backtest_run_id"] == str(result.run_id)
    assert run["tags"]["snapshot_sha256"] == "test-sha"
    assert run["params"]["config.space"] == "log"
    assert run["params"]["tickers"] == '["NVDA", "XOM"]'
    assert run["metrics"]["forecasts_written"] == {0: result.forecasts_written}
    assert set(run["metrics"]) >= {f"seconds/{t}" for t in TICKERS}


def test_failed_backtest_is_tracked_as_failed(engine: Engine, bars) -> None:
    tracker = RecordingTracker()
    with pytest.raises(ValueError, match="No bars"):
        run_backtest(
            engine,
            NaiveForecaster,
            bars,
            "test-sha",
            "V1",
            ["NVDA", "MISSING"],
            TRAIN_END,
            EVAL_END,
            tracker=tracker,
        )
    (run,) = tracker.runs.values()
    assert run["status"] == "FAILED"


def test_v3_backtest_records_its_input_snapshots(engine: Engine, bars) -> None:
    sessions = pd.DatetimeIndex(sorted(bars["session_date"].unique()))
    earnings = pd.concat(
        pd.DataFrame(
            {
                "ticker": t,
                "session_date": earnings_sessions(
                    date(2024, 1, 2), date(2024, 7, 1), i
                ),
            }
        )
        for i, t in enumerate(TICKERS)
    )
    v3 = add_v3_columns(bars, market_frame(sessions), earnings)
    snapshots = {"market": "market-sha", "earnings": "earnings-sha"}
    v1 = backtest(engine, bars)
    result = run_backtest(
        engine,
        NaiveForecaster,
        v3,
        "test-sha",
        "V3",
        TICKERS,
        TRAIN_END,
        EVAL_END,
        input_snapshots=snapshots,
    )
    assert result.forecasts_written == v1.forecasts_written
    with engine.connect() as conn:
        run = conn.execute(
            select(backtest_runs).where(backtest_runs.c.id == result.run_id)
        ).one()
    assert run.input_version == "V3"
    assert run.snapshot_sha256 == "test-sha"
    assert run.config["input_snapshots"] == snapshots
    # Naive reads the close only: its V3 forecasts equal its V1 forecasts.
    stored = {
        v: load_forecasts(engine, {"naive": "1"}, v, TICKERS)
        .sort_values(["ticker", "origin_date", "horizon"])
        .drop(columns="model")
        .reset_index(drop=True)
        for v in ("V1", "V3")
    }
    pd.testing.assert_frame_equal(stored["V1"], stored["V3"])


def test_latest_backtest(engine: Engine, bars) -> None:
    assert latest_backtest(engine, "naive", "1", "V1") is None
    first = backtest(engine, bars)
    backtest(engine, bars)  # resumes: writes nothing, so it is not "latest"
    latest = latest_backtest(engine, "naive", "1", "V1")
    assert latest["id"] == first.run_id
    assert latest["config"]["space"] == "log"


class FakeTimesFM(TimesFM3Forecaster):
    """TimesFM-3's levels and config with a fake backend (no torch)."""

    def __init__(self) -> None:
        super().__init__(FakeBackend())

    def hardware(self) -> str | None:
        return "fake accelerator"


def test_native_levels_are_stored_and_reports_read_the_v1_levels(
    engine: Engine, bars
) -> None:
    result = backtest(engine, bars, FakeTimesFM)

    with engine.connect() as conn:
        run = conn.execute(select(backtest_runs)).one()
        stored = conn.execute(select(forecasts.c.quantiles).limit(1)).scalar_one()
    assert run.config["native_levels"] == list(DECILES)
    assert run.hardware.endswith("| fake accelerator")
    # One map with the V1 levels and the native deciles; shared levels agree.
    assert set(stored) == {f"{q:g}" for q in (*QUANTILES, *DECILES)}

    fc = load_forecasts(engine, {"timesfm3": "1"}, "V1", TICKERS)
    assert len(fc) == result.forecasts_written
    assert (fc["point"] == fc["q0.5"]).all()
    # Shared levels hold the native value itself (no collision in the merge).
    with engine.connect() as conn:
        rows = conn.execute(select(forecasts.c.point, forecasts.c.quantiles)).all()
    assert all(q["0.5"] == point for point, q in rows)
    assert all(q["0.1"] <= q["0.2"] <= q["0.25"] <= q["0.3"] for _, q in rows)


class FakeKronos(KronosForecaster):
    """Kronos's levels and config with a fake backend (no torch)."""

    def __init__(self) -> None:
        super().__init__(FakeKronosBackend())

    def hardware(self) -> str | None:
        return "fake accelerator"


def test_sample_paths_are_stored_next_to_the_quantiles(
    engine: Engine, bars, tmp_path, monkeypatch
) -> None:
    import fintech_larper.evaluation.runner as runner

    monkeypatch.setattr(runner, "ORIGIN_CHUNK", 10)
    result = run_backtest(
        engine,
        FakeKronos,
        bars,
        "sha",
        "V1",
        TICKERS,
        TRAIN_END,
        EVAL_END,
        samples_dir=tmp_path,
    )

    files = sorted(tmp_path.rglob("*.parquet"))
    run_dir = tmp_path / "V1" / "kronos-base-v1" / f"run{result.run_id}"
    assert files and all(run_dir in f.parents for f in files)
    samples = pd.concat(pd.read_parquet(f) for f in files)
    assert len(samples) == result.forecasts_written
    assert len(samples["samples"].iloc[0]) == 200
    with engine.connect() as conn:
        run = conn.execute(select(backtest_runs)).one()
    assert run.config["output"] == "samples"


class InterruptedKronos(FakeKronos):
    calls = 0

    def predict(self, history, horizon):
        InterruptedKronos.calls += 1
        if InterruptedKronos.calls == 8:
            raise KeyboardInterrupt  # Ctrl-C in the middle of a chunk
        return super().predict(history, horizon)


def test_interrupted_run_keeps_finished_chunks_and_resumes(
    engine: Engine, bars, tmp_path, monkeypatch
) -> None:
    import fintech_larper.evaluation.runner as runner

    monkeypatch.setattr(runner, "ORIGIN_CHUNK", 3)
    args = ("sha", "V1", TICKERS, TRAIN_END, EVAL_END)
    with pytest.raises(KeyboardInterrupt):
        run_backtest(engine, InterruptedKronos, bars, *args, samples_dir=tmp_path)

    with engine.connect() as conn:
        first = conn.execute(select(backtest_runs)).one()
    assert first.status == "failed" and first.error == "KeyboardInterrupt"
    assert first.forecasts_written == count_forecasts(engine) == 2 * 3 * 20

    resumed = run_backtest(engine, FakeKronos, bars, *args, samples_dir=tmp_path)
    full = 44 * len(TICKERS) * 20
    assert resumed.forecasts_written == full - first.forecasts_written
    assert count_forecasts(engine) == full


def test_pooled_model_trains_once_per_refit_for_all_tickers(
    engine: Engine, bars, tmp_path
) -> None:
    from fintech_larper.models.kronos_ft import RECORD, KronosFineTunedForecaster
    from tests.test_kronos_ft import TINY, FakeTrainer

    trainer = FakeTrainer()

    class FakeKronosFT(KronosFineTunedForecaster):
        def __init__(self) -> None:
            super().__init__(
                trainer, settings=TINY, models_dir=tmp_path / "models", tickers=TICKERS
            )

        def hardware(self) -> str | None:
            return "fake accelerator"

    tracker = RecordingTracker()
    args = ("sha", "V1", TICKERS, TRAIN_END, EVAL_END)
    result = run_backtest(
        engine,
        FakeKronosFT,
        bars,
        *args,
        tracker=tracker,
        samples_dir=tmp_path / "samples",
    )

    assert result.forecasts_written == 44 * len(TICKERS) * 20
    ((windows, _),) = trainer.trained  # one fine-tune, shared by both tickers
    assert set(windows.counts()) == set(TICKERS)
    assert result.fits == len(TICKERS) and len(trainer.loaded) == 1
    (run,) = tracker.runs.values()
    records = [p for p in run["artifacts"] if p.name == RECORD]
    assert len(records) == 1
    assert run["params"]["config.fine_tuning.settings.steps"] == str(TINY.steps)

    again = run_backtest(engine, FakeKronosFT, bars, *args, samples_dir=tmp_path)
    assert again.forecasts_written == 0 and len(trainer.trained) == 1


class BaselineCombo(QuantileAverage):
    name = "test-combo"
    sources = (NaiveForecaster, DriftForecaster)


def test_derived_model_reads_stored_forecasts_and_records_its_sources(
    engine: Engine, bars
) -> None:
    naive = backtest(engine, bars)
    drift = backtest(engine, bars, DriftForecaster)
    result = backtest(engine, bars, BaselineCombo)
    assert result.forecasts_written == naive.forecasts_written

    with engine.connect() as conn:
        run = conn.execute(
            select(backtest_runs).where(backtest_runs.c.id == result.run_id)
        ).one()
    sources = run.config["sources"]
    assert [r["id"] for r in sources["naive"]["backtest_runs"]] == [naive.run_id]
    assert [r["id"] for r in sources["drift"]["backtest_runs"]] == [drift.run_id]
    assert sources["naive"]["forecasts_read"] == naive.forecasts_written
    assert len(sources["drift"]["forecasts_sha256"]) == 64

    versions = {"naive": "1", "drift": "1", "test-combo": "1"}
    fc = load_forecasts(engine, versions, "V1", TICKERS)
    wide = fc.pivot_table(
        index=["ticker", "origin_date", "horizon"], columns="model", values="q0.9"
    )
    expected = np.sqrt(wide["naive"] * wide["drift"])
    np.testing.assert_allclose(wide["test-combo"], expected, rtol=1e-12)

    # Resumed: nothing is rewritten.
    assert backtest(engine, bars, BaselineCombo).forecasts_written == 0


def test_derived_model_without_stored_sources_fails_before_recording(
    engine: Engine, bars
) -> None:
    backtest(engine, bars)  # naive only
    with pytest.raises(ValueError, match="no stored V1 forecasts"):
        backtest(engine, bars, BaselineCombo)
    with engine.connect() as conn:
        models = conn.execute(select(backtest_runs.c.model)).scalars().all()
    assert models == ["naive"]
