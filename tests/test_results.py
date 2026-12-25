"""The numbers in the README come from summary.json, and summary.json must follow from the saved answers."""

import numpy as np
import pytest

from gestures import annotations, metrics, page, replay, report
from gestures.__main__ import RESULTS, ROOT
from gestures.labels import CODES

SPLITS = annotations.splits(ROOT / "data" / "annotations")


def flat(value, name=""):
    if isinstance(value, dict):
        return {k: v for key, item in value.items() for k, v in flat(item, f"{name}/{key}").items()}
    if isinstance(value, list):
        return {k: v for i, item in enumerate(value) for k, v in flat(item, f"{name}/{i}").items()}
    return {name: value}


def check(counted: dict, saved: dict) -> None:
    """Text and whole numbers must be equal, fractions may differ in the last saved digit."""
    counted, saved = flat(counted), flat(saved)
    assert counted.keys() == saved.keys()
    for key, value in saved.items():
        assert type(counted[key]) is type(value), key
        if isinstance(value, float):
            assert counted[key] == pytest.approx(value, rel=0, abs=2e-4), key
        else:
            assert counted[key] == value, key


def test_saved_numbers_follow_from_the_answers():
    check(report.rounded(report.summary(RESULTS, SPLITS)), report.load(RESULTS / "summary.json"))


def test_the_page_with_tables_has_the_saved_numbers():
    text = page.write(report.load(RESULTS / "summary.json"), report.load(RESULTS / "recordings.json"))
    assert (RESULTS / "README.md").read_text(encoding="utf-8") == text


def test_a_changed_number_is_noticed():
    saved = report.load(RESULTS / "summary.json")
    for change in ({"test_gestures": 1102}, {"most_common_gesture": saved["most_common_gesture"] + 0.001}):
        with pytest.raises(AssertionError):
            check(saved | change, saved)


def test_answers_cover_every_test_gesture_once():
    clips = [g.clip for g in SPLITS["test"]]
    for run in metrics.load(RESULTS / "test_predictions.csv").values():
        assert run.clips == clips
        assert run.truth.tolist() == [g.label for g in SPLITS["test"]]
        assert np.allclose(run.chances.sum(1), 1, atol=1e-2)


def test_the_animation_ends_with_the_answers_of_the_test():
    items = report.load(RESULTS / "replay.json")
    run = metrics.load(RESULTS / "test_predictions.csv")["clip_0"]
    for item in items:
        row = run.clips.index(item["clip"])
        assert item["performed"] == CODES[run.truth[row]]
        assert len(item["chances"]) == annotations.FRAMES
        assert np.allclose(item["chances"][-1], run.chances[row], atol=0.02)
    right = [run.correct[run.clips.index(item["clip"])] for item in items]
    assert right.count(False) == 1  # one real mistake is shown as well


def test_beginning_of_a_gesture_uses_only_frames_already_seen():
    for k, rows in enumerate(replay.beginnings()):
        assert (rows[0], rows[-1], rows.max()) == (0, k, k)
