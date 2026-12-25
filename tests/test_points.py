import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gestures import points  # noqa: E402
from gestures.labels import INDEX  # noqa: E402


@pytest.fixture
def hand():
    """A hand of random shape that moves to the right of the picture."""
    rng = np.random.default_rng(0)
    path = np.stack([np.linspace(0.3, 0.6, 32), np.full(32, 0.5)], axis=1)
    return (path[:, None] + rng.uniform(-0.1, 0.1, (1, 21, 2))).astype(np.float32)


def test_missing_frames_are_filled_on_a_straight_line(hand):
    broken = hand.copy()
    broken[10:15] = np.nan
    filled, found = points.fill_gaps(broken)
    assert np.allclose(filled, hand, atol=1e-6)
    assert found.sum() == 27


def test_a_clip_without_a_hand_gives_finite_numbers():
    assert np.isfinite(points.features(np.full((32, 21, 2), np.nan, np.float32))).all()


def test_place_and_distance_do_not_matter(hand):
    moved = 0.5 * hand + 0.1
    assert np.allclose(points.features(hand), points.features(moved), atol=1e-4)


def test_mirror_turns_the_path_round_and_swaps_the_label(hand):
    turned, label = points.mirror(hand, INDEX["G06"])
    assert label == INDEX["G05"]
    path, back = points.features(hand)[42], points.features(turned)[42]
    assert path[-1] > path[0]
    assert np.allclose(path, -back, atol=1e-4)


def test_the_network_learns_direction_from_a_few_clips(hand):
    """Hands moving right and left are told apart, also hands of a shape that was not in the training."""
    rng = np.random.default_rng(1)
    shapes = [hand + rng.normal(0, 0.03, (1, 21, 2)).astype(np.float32) for _ in range(80)]
    clips = [s if i % 2 else points.mirror(s, 0)[0] for i, s in enumerate(shapes)]
    labels = np.array([INDEX["G06"] if i % 2 else INDEX["G05"] for i in range(80)])
    model = points.train(np.stack(clips[:64]), labels[:64], seed=0, epochs=20, batch=16)
    assert (points.predict(model, np.stack(clips[64:])).argmax(1) == labels[64:]).all()


def test_packed_points_come_back(hand, tmp_path):
    broken = hand.copy()
    broken[3] = np.nan
    points.pack(tmp_path / "points.npz", {"whole": hand, "broken": broken})
    back = points.unpack(tmp_path / "points.npz")
    assert np.allclose(back["whole"], hand, atol=3e-4)
    assert np.allclose(back["broken"], broken, atol=3e-4, equal_nan=True)


def test_points_follow_the_same_three_ways_as_clips(hand):
    left, right = INDEX["G05"], INDEX["G06"]
    seen = {points.augment(hand, right, "clip", np.random.default_rng(seed))[1] for seed in range(20)}
    assert seen == {left, right}
    for variant in ("label", "frame"):
        assert points.augment(hand, right, variant, np.random.default_rng(1))[1] == right
