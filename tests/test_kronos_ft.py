"""Kronos fine-tuned and pooled fits, with a fake trainer: no torch, no
checkpoint. The real training loop is tested by `test_kronos_ft_model.py`."""

import hashlib
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from fintech_larper.calendar import xnys_sessions
from fintech_larper.config import EVAL_END, HISTORY_START, SYMBOLS, TRAIN_END
from fintech_larper.evaluation.runner import generate_forecasts, run_config
from fintech_larper.evaluation.walk_forward import forecast_origins, refit_dates
from fintech_larper.models import MODELS, kronos_ft
from fintech_larper.models.kronos import CONTEXT, KronosForecaster
from fintech_larper.models.kronos_ft import (
    FORECAST,
    GRID_LEARNING_RATES,
    GRID_STEPS,
    INNER_TRAIN_END,
    INNER_VALID_START,
    RECORD,
    SEED_REPEATS,
    WINDOW,
    KronosFineTunedForecaster,
    TrainLog,
    TrainSettings,
    build_windows,
    features,
    fit_key,
    inner_split,
    inner_validation,
    select,
    selected_settings,
)
from tests.factories import stock_frame
from tests.test_kronos import FakeBackend

H = 20
TINY = TrainSettings(learning_rate=1e-5, steps=3)
TEST_TRAIN_END, TEST_EVAL_END = date(2024, 4, 30), date(2024, 6, 28)


class FakeTrainer(FakeBackend):
    """Weights are a hash of what it was trained on; its paths depend on them."""

    def __init__(self, valid_loss=lambda settings: 1.0) -> None:
        super().__init__()
        self.valid_loss = valid_loss
        self.trained: list[tuple] = []
        self.loaded: list = []
        self.reset()

    def reset(self) -> None:
        self.weights, self.settings = b"pretrained", None

    def train(self, windows, settings) -> TrainLog:
        self.trained.append((windows, settings))
        digest = hashlib.sha256(windows.x.tobytes() + windows.stamps.tobytes())
        digest.update(repr(settings).encode())
        self.weights, self.settings = digest.digest(), settings
        return TrainLog([1.0] * settings.steps, 0.5)

    def loss(self, windows, seed) -> float:
        return 2.0 if self.settings is None else self.valid_loss(self.settings)

    def save(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "weights.bin"
        path.write_bytes(self.weights)
        return path

    def load(self, weights) -> None:
        self.weights = weights.read_bytes()
        self.loaded.append(weights)

    def sample(self, context, horizon_dates, n, seed):
        mixed = seed ^ int.from_bytes(self.weights[:7], "little")
        return super().sample(context, horizon_dates, n, mixed)


@pytest.fixture(scope="module")
def pool() -> dict[str, pd.DataFrame]:
    return {
        t: stock_frame(date(2023, 1, 3), date(2024, 7, 1), seed=i)
        for i, t in enumerate(SYMBOLS)
    }


def model(tmp_path, trainer=None, **kwargs) -> KronosFineTunedForecaster:
    kwargs.setdefault("settings", TINY)
    return KronosFineTunedForecaster(
        trainer or FakeTrainer(), models_dir=tmp_path, **kwargs
    )


def origins_of(frame: pd.DataFrame) -> pd.DatetimeIndex:
    return forecast_origins(frame.index, TEST_TRAIN_END, TEST_EVAL_END, H)


# --- Registration and configuration ---------------------------------------------


def test_registered_as_a_pooled_sample_model() -> None:
    cls = MODELS["kronos-base-ft"]
    assert cls is KronosFineTunedForecaster
    assert cls.pooled and cls.output == "samples"
    assert not KronosForecaster.pooled


def test_refits_on_the_spec_dates() -> None:
    sessions = xnys_sessions(HISTORY_START, EVAL_END)
    refits = refit_dates(
        forecast_origins(sessions), KronosFineTunedForecaster.refit_every
    )
    expected = ["2021-12-31", "2022-12-14", "2023-11-29", "2024-11-12", "2025-10-29"]
    assert [d.date().isoformat() for d in refits] == expected


def test_inference_config_is_the_zero_shot_one(tmp_path) -> None:
    config = run_config(model(tmp_path))
    fine_tuning = config.pop("fine_tuning")
    assert config == run_config(KronosForecaster(FakeBackend()))
    assert fine_tuning["settings"]["learning_rate"] == TINY.learning_rate
    assert fine_tuning["pooled"] == sorted(SYMBOLS)


def test_the_recorded_selection_is_used_by_default() -> None:
    # Spec changelog 2026-12-07, "M9 inner validation".
    assert selected_settings() == TrainSettings(learning_rate=1e-5, steps=500)
    assert KronosFineTunedForecaster(FakeTrainer()).settings == selected_settings()


def test_fit_needs_the_inner_validation_result(tmp_path, pool, monkeypatch) -> None:
    monkeypatch.setattr(kronos_ft, "LEARNING_RATE", None)
    monkeypatch.setattr(kronos_ft, "STEPS", None)
    unselected = KronosFineTunedForecaster(FakeTrainer(), models_dir=tmp_path)
    assert unselected.config()["fine_tuning"]["settings"] is None
    with pytest.raises(RuntimeError, match="kronos-ft-validate"):
        unselected.fit_pooled(pool)


def test_fit_needs_every_stock(tmp_path, pool) -> None:
    with pytest.raises(ValueError, match="trained on"):
        model(tmp_path).fit_pooled({"NVDA": pool["NVDA"]})
    with pytest.raises(TypeError, match="pooled"):
        model(tmp_path).fit(pool["NVDA"])


# --- Training windows -------------------------------------------------------------


def test_one_window_per_start_of_every_stock(pool) -> None:
    windows = build_windows(pool)
    assert windows.x.shape == (len(windows), WINDOW, 6) and WINDOW == CONTEXT + 20
    assert windows.stamps.shape == (len(windows), WINDOW, 5)
    assert windows.counts() == {t: len(f) - WINDOW + 1 for t, f in pool.items()}
    assert windows.x.dtype == windows.stamps.dtype == np.float32


def test_windows_are_normalized_like_a_predictor_context(pool) -> None:
    frame = pool["NVDA"]
    windows = build_windows({"NVDA": frame})
    k = 7
    rows = features(frame.iloc[k : k + WINDOW])
    # KronosPredictor.predict_batch: float32, population std, +1e-5, clip 5.
    past = rows[:CONTEXT]
    mean, std = np.mean(past, axis=0), np.std(past, axis=0)
    expected = np.clip((rows - mean) / (std + 1e-5), -5, 5)
    assert np.allclose(windows.x[k], expected, atol=1e-5)
    assert np.array_equal(windows.x[k][:, 4:], np.zeros((WINDOW, 2)))  # no volume


def test_a_window_is_normalized_without_its_future(pool) -> None:
    frame = pool["XOM"]
    future = frame.index[CONTEXT : CONTEXT + 20]  # window 0's forecast sessions
    shocked = frame.copy()
    shocked.loc[future] *= 3.0
    clean, dirty = build_windows({"X": frame}).x[0], build_windows({"X": shocked}).x[0]
    assert np.array_equal(clean[:CONTEXT], dirty[:CONTEXT])
    assert not np.array_equal(clean[CONTEXT:], dirty[CONTEXT:])


def test_calendar_features_are_the_predictors(pool) -> None:
    frame = pool["FDS"]
    stamps = build_windows({"FDS": frame}).stamps[0]
    dates = frame.index[:WINDOW]
    expected = np.column_stack(
        [dates.minute, dates.hour, dates.weekday, dates.day, dates.month]
    )
    assert np.array_equal(stamps, expected)


def test_inner_split_uses_data_up_to_2021_only() -> None:
    frames = {
        t: stock_frame(date(2019, 1, 2), date(2022, 3, 1), seed=i)
        for i, t in enumerate(SYMBOLS)
    }
    train, valid = inner_split(frames)
    assert train.last.max() <= pd.Timestamp(INNER_TRAIN_END)

    sessions = frames["NVDA"].index
    first_valid = sessions[sessions >= pd.Timestamp(INNER_VALID_START)]
    assert valid.last.min() == first_valid[FORECAST - 1]  # all 20 inside
    assert valid.last.max() == sessions[sessions <= pd.Timestamp(TRAIN_END)][-1]

    poisoned = {t: f.copy() for t, f in frames.items()}
    for f in poisoned.values():
        f.loc[f.index > pd.Timestamp(TRAIN_END)] *= 3.0
    for a, b in zip((train, valid), inner_split(poisoned), strict=True):
        assert np.array_equal(a.x, b.x) and np.array_equal(a.stamps, b.stamps)


# --- Inner validation --------------------------------------------------------------


def row(lr, steps, loss, seed=0):
    return {"learning_rate": lr, "steps": steps, "seed": seed, "valid_loss": loss}


def test_select_takes_the_lowest_loss_then_fewer_steps_then_lower_rate() -> None:
    assert select([row(1e-5, 500, 3.0), row(4e-5, 1000, 2.9)])["steps"] == 1000
    tie = [row(1e-5, 2000, 2.90001), row(4e-5, 1000, 2.90004), row(1e-6, 1000, 2.9)]
    assert select(tie) == tie[2]  # equal at 4 decimals: fewer steps, lower rate
    assert select([row(1e-5, 500, 1.0, seed=1), row(1e-5, 500, 2.0)])["seed"] == 0


def test_inner_validation_runs_the_grid_then_the_extra_seeds() -> None:
    frames = {
        t: stock_frame(date(2019, 1, 2), date(2022, 1, 1), seed=i)
        for i, t in enumerate(SYMBOLS)
    }

    def loss(s):  # best: 1e-5 x 2000; seeds add a little noise
        return (
            abs(np.log10(s.learning_rate) + 5)
            + abs(s.steps - 2000) / 1e4
            + s.seed / 1e3
        )

    trainer = FakeTrainer(loss)
    seen = []
    summary = inner_validation(frames, trainer, on_result=seen.append)

    grid_runs = len(GRID_LEARNING_RATES) * len(GRID_STEPS)
    assert len(trainer.trained) == grid_runs + len(SEED_REPEATS) == len(seen)
    assert summary["selected"] == {"learning_rate": 1e-5, "steps": 2000}
    assert [s.seed for _, s in trainer.trained[grid_runs:]] == list(SEED_REPEATS)
    assert summary["pretrained_valid_loss"] == 2.0
    assert summary["seed_spread"] == pytest.approx(0.002)
    assert summary["gap_to_runner_up"] == pytest.approx(0.1)
    train_windows = trainer.trained[0][0]
    assert train_windows.last.max() <= pd.Timestamp(INNER_TRAIN_END)

    resumed = FakeTrainer(loss)
    again = inner_validation(frames, resumed, done=summary["results"][:5])
    assert len(resumed.trained) == len(trainer.trained) - 5
    assert again["selected"] == summary["selected"]


# --- Fine-tuning, cache and leakage ---------------------------------------------------


def test_weights_are_trained_once_and_reused_by_the_other_stocks(
    tmp_path, pool
) -> None:
    trainer = FakeTrainer()
    first, second = model(tmp_path, trainer), model(tmp_path, trainer)
    generate_forecasts(first, pool["NVDA"], origins_of(pool["NVDA"]), pool=pool)
    generate_forecasts(second, pool["XOM"], origins_of(pool["XOM"]), pool=pool)

    assert len(trainer.trained) == 1 and len(trainer.loaded) == 1
    (record_path,) = first.artifacts()
    assert second.artifacts() == [record_path] and record_path.name == RECORD
    record = json.loads(record_path.read_text())
    refit = origins_of(pool["NVDA"])[0]
    assert record["refit_date"] == refit.date().isoformat()
    assert record["losses"] == [1.0] * TINY.steps
    assert record["settings"] == TINY.as_dict()
    windows, settings = trainer.trained[0]
    assert settings == TINY and windows.last.max() == refit
    assert windows.counts() == {
        t: len(f.loc[:refit]) - WINDOW + 1 for t, f in pool.items()
    }


def test_other_data_or_settings_train_again(tmp_path, pool) -> None:
    upto = {t: f.loc[: pd.Timestamp(TEST_TRAIN_END)] for t, f in pool.items()}
    assert fit_key(upto, TINY) != fit_key(upto, TrainSettings(1e-5, 4))
    changed = {t: f.copy() for t, f in upto.items()}
    changed["JJSF"].iloc[-1, 0] *= 1.001
    assert fit_key(upto, TINY) != fit_key(changed, TINY)


def test_tampered_weights_are_rejected(tmp_path, pool) -> None:
    upto = {t: f.loc[: pd.Timestamp(TEST_TRAIN_END)] for t, f in pool.items()}
    model(tmp_path).fit_pooled(upto)
    (weights,) = tmp_path.rglob("weights.bin")
    weights.write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="does not match its recorded sha256"):
        model(tmp_path).fit_pooled(upto)
    weights.unlink()
    with pytest.raises(RuntimeError, match="weights.bin is missing.*Delete"):
        model(tmp_path).fit_pooled(upto)


def test_future_rows_reach_neither_training_nor_earlier_forecasts(
    tmp_path, pool
) -> None:
    frame = pool["NVDA"]
    origins = origins_of(frame)
    cut = origins[len(origins) // 2]
    poisoned = {t: f.copy() for t, f in pool.items()}
    for f in poisoned.values():
        f.loc[f.index > cut] *= 3.0

    clean_trainer, dirty_trainer = FakeTrainer(), FakeTrainer()
    clean, _ = generate_forecasts(
        model(tmp_path / "clean", clean_trainer), frame, origins, pool=pool
    )
    dirty, _ = generate_forecasts(
        model(tmp_path / "dirty", dirty_trainer),
        poisoned["NVDA"],
        origins,
        pool=poisoned,
    )

    (clean_windows, _), (dirty_windows, _) = (
        clean_trainer.trained + dirty_trainer.trained
    )
    assert np.array_equal(clean_windows.x, dirty_windows.x)
    assert np.array_equal(clean_windows.stamps, dirty_windows.stamps)
    before = clean["origin_date"] <= cut
    assert np.array_equal(
        np.stack(clean.loc[before, "samples"]), np.stack(dirty.loc[before, "samples"])
    )
    after = ~before
    assert not np.array_equal(
        np.stack(clean.loc[after, "samples"]), np.stack(dirty.loc[after, "samples"])
    )
