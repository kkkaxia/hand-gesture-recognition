import pytest

from gestures import annotations
from gestures.__main__ import ROOT
from gestures.labels import CODES, INDEX, mirrored

SPLITS = annotations.splits(ROOT / "data" / "annotations")


def test_nobody_is_in_two_splits():
    people = {name: {g.person for g in items} for name, items in SPLITS.items()}
    assert {name: len(p) for name, p in people.items()} == {"train": 30, "validation": 7, "test": 13}
    assert not people["train"] & people["validation"]
    assert not (people["train"] | people["validation"]) & people["test"]


def test_counts_agree_with_the_paper():
    assert len(SPLITS["train"]) + len(SPLITS["validation"]) == 3117
    assert len(SPLITS["test"]) == 1101


@pytest.mark.parametrize("name", ["train", "validation", "test"])
def test_every_split_has_every_gesture(name):
    assert {g.label for g in SPLITS[name]} == set(range(len(CODES)))


def test_frames_are_counted_from_one_in_the_lists_and_from_zero_in_the_video():
    gesture = annotations.Gesture("video", 0, start=11, end=42)
    assert annotations.frame_numbers(gesture).tolist() == list(range(10, 42))


def test_long_and_short_gestures_start_and_end_on_the_right_frames():
    for start, end in ((100, 723), (5, 13)):
        numbers = annotations.frame_numbers(annotations.Gesture("video", 0, start, end))
        assert (numbers[0], numbers[-1], len(numbers)) == (start - 1, end - 1, 32)
        assert sorted(numbers) == numbers.tolist()


def test_mirror_swaps_only_left_and_right():
    changed = {code: CODES[mirrored(INDEX[code])] for code in CODES if mirrored(INDEX[code]) != INDEX[code]}
    assert changed == {"G05": "G06", "G06": "G05"}


def test_four_recordings_are_numbered_by_picture():
    """Pictures counted in the files. The other lists with lost frames go beyond the number of pictures."""
    last = annotations.last_numbers(ROOT / "data" / "annotations")
    assert len(last) == 200
    assert [last[f"1CM1_4_R_#{k}"] for k in (229, 230, 231, 232)] == [3751, 3684, 3747, 3858]
    assert last["1CV12_22_R_#115"] == 4445  # 4397 pictures, 48 lost
