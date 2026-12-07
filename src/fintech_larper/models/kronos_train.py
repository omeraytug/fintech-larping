"""Fine-tuning Kronos-base's predictor (V1 spec §3, "Kronos fine-tuned").

The loop follows the authors' `finetune/train_predictor.py` at the vendored
commit (AdamW, OneCycleLR, gradient clip, the model's own `compute_loss`),
with one change of objective: the loss is masked to the forecast positions.
The vendored classes are used unmodified; `compute_loss` already accepts a
mask. Imported only on first use: it needs the kronos dependency group.
"""

import time
from pathlib import Path

import numpy as np

from fintech_larper.models.kronos import CONTEXT, KronosBackend
from fintech_larper.models.kronos_ft import TrainLog, TrainSettings, Windows

WEIGHTS = "model.safetensors"
EVAL_BATCH = 250


class KronosTrainer(KronosBackend):
    """The zero-shot backend, plus fine-tuning of its predictor's weights.

    Sampling is inherited unchanged, so a fine-tuned model forecasts exactly
    as the zero-shot model does, with other weights.
    """

    def __init__(self, device: str) -> None:
        super().__init__(device)
        self.device = device
        self.model = self.predictor.model
        self.tokenizer = self.predictor.tokenizer
        self.tokenizer.requires_grad_(False)  # frozen (spec §3)
        self._pretrained = {
            k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
        }

    def reset(self) -> None:
        self.model.load_state_dict(self._pretrained)
        self.model.eval()

    def _loss(self, x, stamps):
        """The authors' loss at the forecast positions only.

        Inputs are positions 0 … WINDOW-2 and targets 1 … WINDOW-1; the
        target at input position CONTEXT-1 is the first forecast session.
        `compute_loss` drops positions whose mask is non-zero.
        """
        torch = self.torch
        with torch.no_grad():
            s1, s2 = self.tokenizer.encode(x, half=True)
        logits = self.model(s1[:, :-1], s2[:, :-1], stamps[:, :-1, :])
        positions = torch.arange(s1.shape[1] - 1, device=s1.device)
        ignored = (positions < CONTEXT - 1).long().expand(s1.shape[0], -1)
        loss, _, _ = self.model.head.compute_loss(
            logits[0], logits[1], s1[:, 1:], s2[:, 1:], padding_mask=ignored
        )
        return loss

    def _tensors(self, windows: Windows):
        torch = self.torch
        return (
            torch.from_numpy(windows.x).to(self.device),
            torch.from_numpy(windows.stamps).to(self.device),
        )

    def train(self, windows: Windows, settings: TrainSettings) -> TrainLog:
        torch = self.torch
        length = settings.context + settings.forecast
        if settings.context != CONTEXT or windows.x.shape[1] != length:
            raise ValueError("windows do not match the settings")
        self.reset()
        torch.manual_seed(settings.seed)  # dropout and the sampled coarse token
        rng = np.random.default_rng(settings.seed)  # the batches
        x, stamps = self._tensors(windows)

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=settings.learning_rate,
            betas=settings.betas,
            weight_decay=settings.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=settings.learning_rate,
            total_steps=settings.steps,
            pct_start=settings.pct_start,
            div_factor=settings.div_factor,
        )
        losses = []
        started = time.perf_counter()
        self.model.train()
        try:
            for _ in range(settings.steps):
                batch = torch.from_numpy(
                    rng.integers(0, len(windows), settings.batch)
                ).to(self.device)
                loss = self._loss(x[batch], stamps[batch])
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm=settings.grad_clip
                )
                optimizer.step()
                scheduler.step()
                losses.append(loss.item())
        finally:
            self.model.eval()  # no dropout at inference
        return TrainLog(losses, time.perf_counter() - started)

    def loss(self, windows: Windows, seed: int) -> float:
        torch = self.torch
        self.model.eval()
        torch.manual_seed(seed)
        x, stamps = self._tensors(windows)
        total = 0.0
        with torch.no_grad():
            for i in range(0, len(windows), EVAL_BATCH):
                n = min(EVAL_BATCH, len(windows) - i)
                # Every window has the same number of forecast positions, so
                # batch means weighted by window count give the overall mean.
                total += self._loss(x[i : i + n], stamps[i : i + n]).item() * n
        return total / len(windows)

    def save(self, directory: Path) -> Path:
        from safetensors.torch import save_model

        directory.mkdir(parents=True, exist_ok=True)
        path = directory / WEIGHTS
        save_model(self.model, str(path))
        return path

    def load(self, weights: Path) -> None:
        from safetensors.torch import load_model

        load_model(self.model, str(weights), device=self.device)
        self.model.eval()
