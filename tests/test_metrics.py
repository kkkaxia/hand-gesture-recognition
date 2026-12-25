import numpy as np
import pytest

from gestures import metrics


def test_confusion_and_recall_on_a_table_counted_by_hand():
    truth, answers = np.array([0, 0, 0, 1, 1, 2]), np.array([0, 0, 1, 1, 0, 2])
    table = metrics.confusion(truth, answers, 3)
    assert table.tolist() == [[2, 1, 0], [1, 1, 0], [0, 0, 1]]
    assert metrics.recall(table) == pytest.approx([2 / 3, 1 / 2, 1])


def test_interval_has_no_width_when_everybody_is_equal():
    people = np.repeat(["a", "b", "c"], 4)
    assert metrics.person_interval(np.tile([1, 1, 0, 1], 3), people) == (0.75, 0.75)


def test_drawing_people_gives_a_wider_interval_than_drawing_clips():
    rng = np.random.default_rng(0)
    levels = rng.uniform(0.5, 1, 13)
    scores = np.concatenate([rng.random(85) < level for level in levels])
    people = np.repeat([f"p{i:02}" for i in range(13)], 85)
    clips = np.array([str(i) for i in range(len(scores))])
    width = [high - low for low, high in (metrics.person_interval(scores, who) for who in (people, clips))]
    assert width[0] > 2 * width[1]


def test_verdict():
    assert metrics.verdict(-0.01, 0.02) == "within noise"
    assert metrics.verdict(0.01, 0.02) == "better"
    assert metrics.verdict(-0.03, -0.01) == "worse"
