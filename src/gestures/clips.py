"""Clips for the video network and the three ways of changing them at random during training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms.v2 import functional as F

from .annotations import Gesture
from .labels import VARIANTS, mirrored
from .prepare import load_strip, require

CROP = 112
# Statistics of Kinetics-400, on which the network was pretrained.
MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(1, 3, 1, 1)
STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(1, 3, 1, 1)


def change(frames: torch.Tensor, rng: np.random.Generator) -> tuple[torch.Tensor, bool]:
    """One random crop, mirror and change of colours for all given frames, and whether they were mirrored."""
    top, left = (int(rng.integers(size - CROP + 1)) for size in frames.shape[-2:])
    frames = frames[..., top : top + CROP, left : left + CROP]
    brightness, contrast, saturation = rng.uniform(0.7, 1.3, 3)
    frames = F.adjust_brightness(frames, brightness)
    frames = F.adjust_contrast(frames, contrast)
    frames = F.adjust_saturation(frames, saturation)
    frames = F.adjust_hue(frames, rng.uniform(-0.1, 0.1))
    mirror = bool(rng.random() < 0.5)
    return (frames.flip(-1) if mirror else frames), mirror


def augment(frames: torch.Tensor, label: int, variant: str, rng: np.random.Generator) -> tuple[torch.Tensor, int]:
    """Change a training clip (frames x 3 x height x width, values 0 to 1) in one of the three ways."""
    whole_clip, label_follows = VARIANTS[variant]
    if not whole_clip:
        return torch.cat([change(frame, rng)[0] for frame in frames.split(1)]), label
    frames, mirror = change(frames, rng)
    return frames, mirrored(label) if mirror and label_follows else label


def to_input(frames: torch.Tensor) -> torch.Tensor:
    """Normalised clip in the order the network expects: channels, frames, height, width."""
    return ((frames - MEAN) / STD).transpose(0, 1)


class Clips(Dataset):
    """Gestures cut by `prepare`. Without a variant the clip is only cropped in the middle."""

    def __init__(self, work: Path, gestures: list[Gesture], variant: str | None = None, seed: int = 0) -> None:
        self.work, self.gestures, self.variant, self.seed = work, gestures, variant, seed
        self.epoch = 0
        files = [self.path(gesture) for gesture in gestures]
        require(files, "gestures cut out of the videos", "Run `python -m gestures prepare` first.")

    def path(self, gesture: Gesture) -> Path:
        return self.work / "clips" / f"{gesture.clip}.jpg"

    def __len__(self) -> int:
        return len(self.gestures)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        gesture = self.gestures[i]
        strip = load_strip(self.path(gesture))
        frames, label = torch.from_numpy(strip).permute(0, 3, 1, 2).float() / 255, gesture.label
        if self.variant is None:
            frames = F.center_crop(frames, [CROP, CROP])
        else:  # the draw depends only on the run, the epoch and the clip, not on the number of workers
            frames, label = augment(frames, label, self.variant, np.random.default_rng([self.seed, self.epoch, i]))
        return to_input(frames), label
