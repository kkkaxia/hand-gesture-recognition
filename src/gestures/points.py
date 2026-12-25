"""The light method: 21 hand points per frame from MediaPipe and a small network over time."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .labels import CODES, VARIANTS, mirrored

UNIT = 2_000  # a third of a pixel in these videos
MISSING = -3  # far outside every picture
ASPECT = 640 / 480  # points are given as shares of the width and the height
WRIST, MIDDLE_KNUCKLE = 0, 9
CHANNELS = 21 * 2 + 2 + 1 + 1


def pack(path: Path, points: dict[str, np.ndarray]) -> None:
    """Write the points of all clips to one small file: whole numbers, in two-thousandths of the picture.

    Differences between frames are stored, because they are small and compress well.
    """
    whole = np.rint(np.nan_to_num(np.stack(list(points.values())), nan=MISSING) * UNIT).astype(np.int16)
    steps = np.diff(whole, axis=1, prepend=np.int16(0))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, clips=np.array(list(points)), steps=steps)


def unpack(path: Path) -> dict[str, np.ndarray]:
    """Points of every clip, frames x 21 x 2, with NaN where no hand was found."""
    with np.load(path) as file:
        whole = np.cumsum(file["steps"], axis=1, dtype=np.int16)
        clips = file["clips"].tolist()
    points = whole.astype(np.float32) / UNIT
    points[whole[:, :, 0, 0] == MISSING * UNIT] = np.nan
    return dict(zip(clips, points, strict=True))


def fill_gaps(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Frames without a detected hand get a value between their neighbours. Also returns where a hand was found."""
    found = ~np.isnan(points[:, 0, 0])
    if not found.any():
        return np.zeros_like(points), found
    frames, flat = np.arange(len(points)), points.reshape(len(points), -1)
    filled = np.stack([np.interp(frames, frames[found], column[found]) for column in flat.T], axis=1)
    return filled.reshape(points.shape).astype(np.float32), found


def features(points: np.ndarray) -> np.ndarray:
    """Channels x frames: shape of the hand, path of the wrist, size of the hand, and whether it was found.

    Everything is measured in hand sizes, so the distance from the camera does not matter.
    """
    xy, found = fill_gaps(points)
    xy = xy * np.array([ASPECT, 1.0], dtype=np.float32)
    size = np.linalg.norm(xy[:, MIDDLE_KNUCKLE] - xy[:, WRIST], axis=1)
    typical = max(float(np.median(size)), 1e-3)
    shape = (xy - xy[:, [WRIST]]) / typical
    path = (xy[:, WRIST] - xy[:, WRIST].mean(0)) / typical
    parts = [shape.reshape(len(xy), -1), path, size[:, None] / typical, found[:, None]]
    return np.concatenate(parts, axis=1).astype(np.float32).T


def mirror(points: np.ndarray, label: int) -> tuple[np.ndarray, int]:
    return np.stack([1 - points[..., 0], points[..., 1]], axis=-1), mirrored(label)


def change(points: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, bool]:
    """One random mirror and turn for all given frames, and whether they were mirrored."""
    mirrored_now = bool(rng.random() < 0.5)
    if mirrored_now:
        points = mirror(points, 0)[0]
    angle = rng.uniform(-0.25, 0.25)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    scale = np.array([ASPECT, 1.0])
    return ((points - 0.5) * scale) @ turn.T / scale + 0.5, mirrored_now


def augment(points: np.ndarray, label: int, variant: str, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Change a training gesture in one of the three ways, then shift it in time and lose a few frames."""
    whole_clip, label_follows = VARIANTS[variant]
    if whole_clip:
        points, turned = change(points, rng)
        label = mirrored(label) if turned and label_follows else label
    else:
        points = np.stack([change(frame, rng)[0] for frame in points])
    first, last = rng.uniform(0, 0.1), rng.uniform(0.9, 1)
    points = points[np.rint(np.linspace(first, last, len(points)) * (len(points) - 1)).astype(int)].copy()
    points += rng.normal(0, 0.003, points.shape)
    points[rng.random(len(points)) < 0.05] = np.nan
    return points.astype(np.float32), label


class PointNet(nn.Module):
    """Convolutions over time with growing gaps, then the mean and the maximum over the clip."""

    def __init__(self, width: int = 128, dropout: float = 0.4) -> None:
        super().__init__()
        self.start = nn.Sequential(nn.Conv1d(CHANNELS, width, 5, padding=2), nn.BatchNorm1d(width), nn.ReLU())
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(width, width, 3, padding=gap, dilation=gap),
                nn.BatchNorm1d(width),
                nn.ReLU(),
                nn.Dropout(dropout / 2),
                nn.Conv1d(width, width, 3, padding=1),
                nn.BatchNorm1d(width),
            )
            for gap in (1, 2, 4)
        )
        self.end = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * width, len(CODES)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.start(x)
        for block in self.blocks:
            x = F.relu(x + block(x))
        return self.end(torch.cat([x.mean(2), x.amax(2)], dim=1))


def to_batch(points: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.stack([features(p) for p in points]))


def train(
    points: np.ndarray, labels: np.ndarray, seed: int, variant: str = "clip", epochs: int = 60, batch: int = 64
) -> PointNet:
    """Train on the processor, about a minute for all training clips."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = PointNet()
    steps = epochs * (len(points) // batch)
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=steps)
    for _ in range(epochs):
        changed = [augment(p, int(y), variant, rng) for p, y in zip(points, labels, strict=True)]
        x, y = to_batch([p for p, _ in changed]), torch.tensor([label for _, label in changed])
        model.train()
        for rows in torch.randperm(len(x))[: len(x) // batch * batch].split(batch):
            optimizer.zero_grad()
            F.cross_entropy(model(x[rows]), y[rows]).backward()
            optimizer.step()
            schedule.step()
    return model.eval()


@torch.inference_mode()
def predict(model: PointNet, points: np.ndarray) -> np.ndarray:
    return model.eval()(to_batch(points)).softmax(1).numpy()
