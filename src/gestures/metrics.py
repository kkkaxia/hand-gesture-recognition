"""Accuracy on people the network has never seen, and how far it could move with other people."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .annotations import Gesture
from .labels import CODES, INDEX

RESAMPLES = 10_000


@dataclass(frozen=True)
class Predictions:
    """Answers of one trained model for the test gestures."""

    clips: list[str]
    people: np.ndarray
    truth: np.ndarray
    chances: np.ndarray  # clips x classes, rounded in the file
    answers: np.ndarray

    @property
    def correct(self) -> np.ndarray:
        return self.answers == self.truth


def save(path: Path, gestures: list[Gesture], runs: dict[str, np.ndarray]) -> None:
    """One row per run and gesture, so that every number can be counted again without the model."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    with partial.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["run", "clip", "person", "truth", "predicted", *CODES])
        for run, chances in runs.items():
            for gesture, row in zip(gestures, chances, strict=True):
                answer = CODES[int(row.argmax())]
                shown = [f"{p:.3f}" for p in row]
                writer.writerow([run, gesture.clip, gesture.person, CODES[gesture.label], answer, *shown])
    partial.replace(path)


def load(path: Path) -> dict[str, Predictions]:
    rows: dict[str, list[dict[str, str]]] = {}
    with path.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            rows.setdefault(row["run"], []).append(row)
    return {
        run: Predictions(
            clips=[r["clip"] for r in items],
            people=np.array([r["person"] for r in items]),
            truth=np.array([INDEX[r["truth"]] for r in items]),
            chances=np.array([[float(r[code]) for code in CODES] for r in items]),
            answers=np.array([INDEX[r["predicted"]] for r in items]),
        )
        for run, items in rows.items()
    }


def confusion(truth: np.ndarray, answers: np.ndarray, classes: int = len(CODES)) -> np.ndarray:
    """Rows are the performed gestures, columns the answers."""
    table = np.zeros((classes, classes), dtype=int)
    np.add.at(table, (truth, answers), 1)
    return table


def recall(table: np.ndarray) -> np.ndarray:
    return table.diagonal() / table.sum(1)


def by_person(scores: np.ndarray, people: np.ndarray) -> dict[str, float]:
    return {person: float(scores[people == person].mean()) for person in np.unique(people).tolist()}


def ranking(accuracy: dict[str, float]) -> list[str]:
    """People from the best recognised to the worst. Their place in this list is their number in tables and figures."""
    return sorted(accuracy, key=lambda person: (-accuracy[person], person))


def person_interval(scores: np.ndarray, people: np.ndarray, seed: int = 0) -> tuple[float, float]:
    """95% interval of the mean score when whole people, not single clips, are drawn again.

    Clips of one person resemble each other, so drawing clips would give an interval that is too narrow.
    """
    names, owner = np.unique(people, return_inverse=True)
    totals, counts = np.bincount(owner, scores), np.bincount(owner)
    drawn = np.random.default_rng(seed).integers(len(names), size=(RESAMPLES, len(names)))
    means = totals[drawn].sum(1) / counts[drawn].sum(1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def verdict(low: float, high: float) -> str:
    """A difference whose interval contains zero is not a result."""
    return "within noise" if low <= 0 <= high else ("better" if low > 0 else "worse")
