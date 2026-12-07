"""Fine-tuning the real Kronos-base predictor (`make test-kronos`).

Needs the kronos group and the pinned checkpoints (`make kronos-download`).
A few real training steps on synthetic data; GPU if there is one. Not part
of `make check` or CI.
"""

from datetime import date

import numpy as np
import pytest

from fintech_larper.calendar import next_sessions
from fintech_larper.config import SYMBOLS
from fintech_larper.models.gpu import default_device
from fintech_larper.models.kronos import CONTEXT, GROUP, _shared_backend
from fintech_larper.models.kronos_ft import FORECAST, TrainSettings, build_windows
from tests.factories import stock_frame

pytestmark = pytest.mark.kronos
torch = pytest.importorskip("torch")
pytest.importorskip("einops")


@pytest.fixture(scope="module")
def trainer():
    from fintech_larper.models.kronos_train import KronosTrainer

    return KronosTrainer(default_device(GROUP))


@pytest.fixture(scope="module")
def windows():
    pool = {
        t: stock_frame(date(2023, 1, 3), date(2024, 7, 1), seed=i)
        for i, t in enumerate(SYMBOLS)
    }
    return build_windows(pool)


@pytest.fixture(scope="module")
def context():
    frame = stock_frame()
    ctx = frame.iloc[-CONTEXT:]
    return ctx, next_sessions(ctx.index[-1], FORECAST)


def test_context_tokens_do_not_depend_on_the_forecast_sessions(
    trainer, windows
) -> None:
    """The tokenizer's encoder is causal, so a training window's context is
    tokenized as inference tokenizes the same context alone."""
    x = torch.from_numpy(windows.x[:16]).to(trainer.device)
    with torch.no_grad():
        full = trainer.tokenizer.encode(x, half=True)
        alone = trainer.tokenizer.encode(x[:, :CONTEXT], half=True)
    for a, b in zip(full, alone, strict=True):
        same = (a[:, :CONTEXT] == b).float().mean().item()
        assert same > 0.99  # kernels may differ by length; tokens must not


def test_loss_counts_only_the_forecast_positions(trainer, windows, monkeypatch) -> None:
    masks = []
    compute_loss = trainer.model.head.compute_loss

    def spy(*args, padding_mask=None):
        masks.append(padding_mask)
        return compute_loss(*args, padding_mask=padding_mask)

    monkeypatch.setattr(trainer.model.head, "compute_loss", spy)
    trainer.reset()
    trainer.loss(windows, seed=0)
    counted = masks[0] == 0  # compute_loss keeps positions whose mask is 0
    assert (counted.sum(dim=1) == FORECAST).all()
    assert counted[:, CONTEXT - 1 :].all()  # targets t+1 ... t+20


def test_validation_loss_is_reproducible(trainer, windows) -> None:
    trainer.reset()
    assert trainer.loss(windows, seed=0) == pytest.approx(
        trainer.loss(windows, seed=0), rel=1e-6
    )


def test_training_steps_lower_the_loss_and_leave_eval_mode(trainer, windows) -> None:
    trainer.reset()
    before = trainer.loss(windows, seed=0)
    log = trainer.train(windows, TrainSettings(learning_rate=4e-5, steps=20))
    assert len(log.losses) == 20 and np.isfinite(log.losses).all()
    assert not trainer.model.training and not trainer.tokenizer.training
    assert trainer.loss(windows, seed=0) < before


def test_tokenizer_stays_frozen(trainer, windows) -> None:
    before = {k: v.clone() for k, v in trainer.tokenizer.state_dict().items()}
    trainer.train(windows, TrainSettings(learning_rate=4e-5, steps=3))
    after = trainer.tokenizer.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_reset_restores_the_zero_shot_forecasts(trainer, windows, context) -> None:
    ctx, dates = context
    zero_shot = _shared_backend(trainer.device).sample(ctx, dates, 8, 1)
    trainer.train(windows, TrainSettings(learning_rate=4e-5, steps=5))
    tuned = trainer.sample(ctx, dates, 8, 1)
    trainer.reset()
    assert np.array_equal(trainer.sample(ctx, dates, 8, 1), zero_shot)
    assert not np.array_equal(tuned, zero_shot)


def test_saved_weights_reload_to_the_same_forecasts(
    trainer, windows, context, tmp_path
) -> None:
    ctx, dates = context
    trainer.train(windows, TrainSettings(learning_rate=4e-5, steps=5))
    tuned = trainer.sample(ctx, dates, 8, 1)
    weights = trainer.save(tmp_path)
    trainer.reset()
    trainer.load(weights)
    assert np.array_equal(trainer.sample(ctx, dates, 8, 1), tuned)
