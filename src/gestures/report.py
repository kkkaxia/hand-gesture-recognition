"""Counts every number of the README from the saved answers. Needs neither the videos nor the networks."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import annotations, metrics
from .labels import CODES, INDEX

PUBLISHED = {  # 32 frames, https://gibranbenitez.github.io/IPN_Hand/Results
    "ResNet-50, RGB": 0.7310,
    "C3D, RGB": 0.7775,
    "ResNeXt-101, RGB": 0.8359,
    "ResNeXt-101, RGB and optical flow": 0.8632,
}
VIDEO = ("clip", "label", "frame")
SIDES = [INDEX["G05"], INDEX["G06"]]
PAIRS = [  # what is compared with what, on the same gestures
    ("clip", "label"),
    ("clip", "frame"),
    ("points", "points_label"),
    ("points", "points_frame"),
    ("clip", "points"),
    ("together", "clip"),
    ("together", "points"),
]


def grouped(runs: dict[str, metrics.Predictions]) -> dict[str, list[metrics.Predictions]]:
    """clip_0 and clip_1 are two runs of the method `clip`, started from different random numbers."""
    methods = defaultdict(list)
    for name, run in runs.items():
        methods[name.rsplit("_", 1)[0]].append(run)
    return dict(methods)


def score(runs: list[metrics.Predictions]) -> np.ndarray:
    """For every test gesture: the share of runs that got it right."""
    return np.mean([run.correct for run in runs], axis=0)


def table(runs: list[metrics.Predictions]) -> np.ndarray:
    return sum(metrics.confusion(run.truth, run.answers) for run in runs)


def together(video: metrics.Predictions, light: metrics.Predictions) -> metrics.Predictions:
    """The mean of the probabilities of both networks. Nothing is trained."""
    chances = (video.chances + light.chances) / 2
    return replace(video, chances=chances, answers=chances.argmax(1))


def compare(runs: list[metrics.Predictions], other: list[metrics.Predictions], only: list[int] | None = None) -> dict:
    """How many percentage points the first method is ahead on the same gestures of the same people."""
    chosen = np.isin(runs[0].truth, only) if only else np.full(len(runs[0].truth), True)
    difference = (score(runs) - score(other))[chosen]
    low, high = metrics.person_interval(difference, runs[0].people[chosen])
    ends = [100 * low, 100 * high]
    return {"points": 100 * float(difference.mean()), "interval": ends, "verdict": metrics.verdict(low, high)}


def describe(runs: list[metrics.Predictions]) -> dict:
    scores, counts = score(runs), table(runs)
    sides = counts[np.ix_(SIDES, SIDES)]
    return {
        "runs": [float(run.correct.mean()) for run in runs],
        "accuracy": float(scores.mean()),
        "interval": list(metrics.person_interval(scores, runs[0].people)),
        "mean_recall": float(metrics.recall(counts).mean()),
        "recall": dict(zip(CODES, metrics.recall(counts).tolist(), strict=True)),
        "people": metrics.by_person(scores, runs[0].people),
        "left_right_recall": float(sides.trace() / counts[SIDES].sum()),
        "left_right_swapped": float((sides.sum() - sides.trace()) / counts[SIDES].sum()),
    }


def without(runs: list[metrics.Predictions], recordings: set[str]) -> dict:
    """The same accuracy when the gestures of some recordings are left out."""
    kept = np.array([clip.rsplit("_", 1)[0] not in recordings for clip in runs[0].clips])
    scores = score(runs)[kept]
    interval = metrics.person_interval(scores, runs[0].people[kept])
    return {"gestures": int(kept.sum()), "accuracy": float(scores.mean()), "interval": list(interval)}


def by_recording(runs: list[metrics.Predictions], recordings: set[str]) -> dict[str, float]:
    names = np.array([clip.rsplit("_", 1)[0] for clip in runs[0].clips])
    return {video: float(score(runs)[names == video].mean()) for video in sorted(recordings)}


def unconfirmed(methods: dict[str, list[metrics.Predictions]], recordings: dict[str, dict], test: set[str]) -> dict:
    """Accuracy without the recordings whose numbering cannot be confirmed, by two rules.

    The rule written down before the test took only recordings that also lost frames. After the test the low accuracy of
    two recordings led to a closer look: a list can be made for a shorter file even when nothing was lost.
    """
    after = {video for video in recordings if video in test}
    before = {video for video in after if recordings[video]["lost"]}
    rules = {"rule_before_the_test": before, "rule_after_the_test": after}
    return {
        **{
            rule: {
                "recordings_left_out": len(chosen),
                "methods": {name: without(runs, chosen) for name, runs in methods.items()},
            }
            for rule, chosen in rules.items()
        },
        "left_out": {name: by_recording(methods[name], after) for name in ("clip", "points")},
    }


def length_baseline(splits: dict[str, list[annotations.Gesture]], bins: int = 20) -> float:
    """Accuracy of a guess made only from how long the gesture lasts."""
    length = {name: np.array([g.length for g in items]) for name, items in splits.items()}
    label = {name: np.array([g.label for g in items]) for name, items in splits.items()}
    edges = np.unique(np.quantile(length["train"], np.linspace(0, 1, bins + 1)))[1:-1]
    group = np.digitize(length["train"], edges)
    guess = np.array([np.bincount(label["train"][group == b]).argmax() for b in range(len(edges) + 1)])
    return float((guess[np.digitize(length["test"], edges)] == label["test"]).mean())


def mistakes(runs: list[metrics.Predictions], count: int = 6) -> list[dict]:
    """The most frequent wrong answers, as a share of the performed gestures of that kind."""
    counts = table(runs)
    pairs = [(int(counts[i, j]), i, j) for i, j in np.ndindex(counts.shape) if i != j]
    return [
        {"performed": CODES[i], "answer": CODES[j], "share": n / int(counts[i].sum())}
        for n, i, j in sorted(pairs, reverse=True)[:count]
    ]


def summary(results: Path, splits: dict[str, list[annotations.Gesture]]) -> dict:
    methods = grouped(metrics.load(results / "test_predictions.csv"))
    # The first run of every video network gives the main numbers, a later one only shows how much they move.
    repeats = {name: methods[name] for name in VIDEO}
    methods |= {name: runs[:1] for name, runs in repeats.items()}
    first = methods["clip"][0]
    means = [together(first, light) for light in methods["points"]]
    methods["together"] = means[:1]
    recordings = load(results / "recordings.json")["not_confirmed_recordings"]
    most_common = np.bincount([g.label for g in splits["train"]]).argmax()
    return {
        "test_gestures": len(first.truth),
        "test_people": len(set(first.people)),
        "most_common_gesture": float((first.truth == most_common).mean()),
        "length_only": length_baseline(splits),
        "published": PUBLISHED,
        "methods": {name: describe(runs) for name, runs in methods.items()},
        "repeats": {name: [float(run.correct.mean()) for run in runs] for name, runs in repeats.items()},
        "together_with_every_run_of_hand_points": [float(run.correct.mean()) for run in means],
        "without_unconfirmed_recordings": unconfirmed(methods, recordings, {g.video for g in splits["test"]}),
        "differences": {f"{a} - {b}": compare(methods[a], methods[b]) for a, b in PAIRS},
        "differences_left_right": {f"{a} - {b}": compare(methods[a], methods[b], SIDES) for a, b in PAIRS[:4]},
        "most_frequent_mistakes": {name: mistakes(methods[name]) for name in ("clip", "points")},
    }


def rounded(value, digits: int = 4):
    if isinstance(value, dict):
        return {k: rounded(v, digits) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [rounded(v, digits) for v in value]
    return round(value, digits) if isinstance(value, float) else value


def save(path: Path, numbers: dict) -> None:
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(rounded(numbers), indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
