"""Reads the lists of IPN Hand and divides the people into training, validation and test."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .labels import INDEX, NO_GESTURE

FRAMES = 32  # frames taken from every gesture, as in the published results
VALIDATION_PEOPLE = 7
SPLIT_SEED = 0


@dataclass(frozen=True)
class Gesture:
    """One performed gesture: frames start to end of a video, counted from 1, both included."""

    video: str
    label: int
    start: int
    end: int

    @property
    def person(self) -> str:
        """1CM42_11_R_#205 is a recording of person 1CM42_11. Everybody has four."""
        return "_".join(self.video.split("_")[:2])

    @property
    def clip(self) -> str:
        return f"{self.video}_{self.start}"

    @property
    def length(self) -> int:
        return self.end - self.start + 1


def read(path: Path) -> list[Gesture]:
    gestures = []
    for line in path.read_text(encoding="utf-8").split():
        video, code, _, start, end, _ = line.split(",")
        if code != NO_GESTURE:
            gestures.append(Gesture(video, INDEX[code], int(start), int(end)))
    return gestures


def last_numbers(folder: Path) -> dict[str, int]:
    """The last frame number given in the lists for every video, pauses between the gestures included."""
    last: dict[str, int] = {}
    for name in ("Annot_TrainList.txt", "Annot_TestList.txt"):
        for line in (folder / name).read_text(encoding="utf-8").split():
            video, *_, end, _ = line.split(",")
            last[video] = max(last.get(video, 0), int(end))
    return last


def splits(folder: Path) -> dict[str, list[Gesture]]:
    """Test is the official test list. Validation is seven people taken out of the training list."""
    known = read(folder / "Annot_TrainList.txt")
    people = sorted({g.person for g in known})
    held_out = set(random.Random(SPLIT_SEED).sample(people, VALIDATION_PEOPLE))
    return {
        "train": [g for g in known if g.person not in held_out],
        "validation": [g for g in known if g.person in held_out],
        "test": read(folder / "Annot_TestList.txt"),
    }


def frame_numbers(gesture: Gesture, count: int = FRAMES) -> np.ndarray:
    """Positions in the video, counted from 0, of frames spread evenly over a gesture."""
    return gesture.start - 1 + np.linspace(0, gesture.length - 1, count, dtype=int)
