"""Training one epoch at a time. An interrupted run continues and ends with the same numbers."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


@dataclass(frozen=True)
class Settings:
    epochs: int = 8
    batch: int = 8
    rate: float = 1e-4
    head_rate: float = 1e-3  # the last layer starts from random values
    decay: float = 0.01
    warmup: int = 100  # steps


def rate_at(step: int, steps: int, warmup: int) -> float:
    """Share of the learning rate: a short linear start, then half of a cosine down to zero."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))


def optimizer_for(model: nn.Module, settings: Settings) -> torch.optim.Optimizer:
    trained = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    groups = [
        {"params": [p for name, p in trained if ".fc." not in name], "rate": settings.rate},
        {"params": [p for name, p in trained if ".fc." in name], "rate": settings.head_rate},
    ]
    return torch.optim.AdamW([g | {"lr": g["rate"]} for g in groups], weight_decay=settings.decay)


def autocast(where: torch.device) -> torch.autocast:
    return torch.autocast(where.type, torch.bfloat16, enabled=where.type != "cpu")


def one_epoch(model, optimizer, data: Dataset, settings: Settings, epoch: int, seed: int, where, workers=4) -> float:
    """Train on every clip once and return the mean loss."""
    data.epoch = epoch
    order = torch.Generator().manual_seed(seed * 1000 + epoch)
    loader = DataLoader(
        data, settings.batch, shuffle=True, generator=order, num_workers=workers, drop_last=len(data) > settings.batch
    )
    model.train()
    total = torch.zeros((), device=where)
    for i, (clips, labels) in enumerate(loader):
        share = rate_at(epoch * len(loader) + i, settings.epochs * len(loader), settings.warmup)
        for group in optimizer.param_groups:
            group["lr"] = group["rate"] * share
        optimizer.zero_grad()
        with autocast(where):
            loss = nn.functional.cross_entropy(model(clips.to(where)), labels.to(where))
        loss.backward()
        optimizer.step()
        total += loss.detach()
    return float(total) / len(loader)


@torch.inference_mode()
def predict(model, data: Dataset, where, batch: int = 16, workers: int = 4) -> np.ndarray:
    """Probabilities, clips x classes, in the order of the data."""
    model.eval()
    parts = []
    for clips, _ in DataLoader(data, batch, num_workers=workers):
        with autocast(where):
            scores = model(clips.to(where))
        parts.append(scores.float().softmax(1).cpu().numpy())
    return np.concatenate(parts)


class Run:
    """A training that lives in a folder: the last state, the best weights and the history."""

    def __init__(self, folder: Path, model: nn.Module, settings: Settings, seed: int, where: torch.device) -> None:
        self.folder, self.settings, self.seed, self.where = folder, settings, seed, where
        self.model = model.to(where)
        self.optimizer = optimizer_for(self.model, settings)
        self.history: list[dict[str, float]] = []

    @property
    def state_file(self) -> Path:
        return self.folder / "state.pt"

    @property
    def best_file(self) -> Path:
        return self.folder / "best.pt"

    def resume(self) -> None:
        if not self.state_file.exists():
            return
        state = torch.load(self.state_file, map_location="cpu", weights_only=True)
        if state["settings"] != asdict(self.settings):
            raise ValueError(f"{self.folder} was started with other settings: {state['settings']}")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.history = state["history"]

    def step(self, train: Dataset, validation: Dataset, truth: np.ndarray, workers: int = 4) -> dict[str, float]:
        """One epoch, then validation. The weights are kept when validation has never been better."""
        start, epoch = time.perf_counter(), len(self.history)
        loss = one_epoch(self.model, self.optimizer, train, self.settings, epoch, self.seed, self.where, workers)
        chances = predict(self.model, validation, self.where, workers=workers)
        row = {
            "epoch": epoch + 1,
            "train_loss": loss,
            "validation_loss": float(-np.log(chances[np.arange(len(truth)), truth] + 1e-9).mean()),
            "validation_accuracy": float((chances.argmax(1) == truth).mean()),
            "minutes": (time.perf_counter() - start) / 60,
        }
        is_best = all(row["validation_accuracy"] > old["validation_accuracy"] for old in self.history)
        self.history.append(row)
        self.folder.mkdir(parents=True, exist_ok=True)
        if is_best:
            torch.save(self.model.state_dict(), self.best_file)
        partial = self.state_file.with_suffix(".tmp")  # an interrupted save must not destroy the last state
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "history": self.history,
                "settings": asdict(self.settings),
            },
            partial,
        )
        partial.replace(self.state_file)
        return row

    def load_best(self) -> None:
        self.model.load_state_dict(torch.load(self.best_file, map_location=self.where, weights_only=True))
