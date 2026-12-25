# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), versions follow [SemVer](https://semver.org/).

## [1.0.0] - 2026-12-25

### Changed

- Four scripts became one package, `gestures`, started with `python -m gestures`.
- Training goes one epoch at a time and continues after a break. The first two groups of layers are frozen, a 3D convolution is computed as a
  2D one.
- Seven people from the training list choose the epoch. The 13 test people are used once, at the end.

### Fixed

- Random changes of a clip are drawn once per clip. The first version drew them again for every frame, so neighbouring frames were mirrored and
  cropped differently. Together with the wrong label below this costs 11.2 points on the 1101 test gestures:
  77.1% before, 88.3% after, one run each.
- A mirrored throw to the left is now labelled as a throw to the right, and the other way round. On video the difference is within noise (89.9%
  before, 88.3% after, one run each). With hand points the two throws go from 87.7% to 93.5%, five runs each.
- Clips are normalised with the mean and deviation of Kinetics-400, on which the network was trained before. The first version used ImageNet.
- The lists count frames from 1 and OpenCV from 0. The first version started one frame late in 418 of 421 gestures checked in 20 recordings.
- Four recordings of one person are numbered differently from the rest, and 65 of their 84 gestures were cut 44 or 45 frames too early.
- A missing frame no longer stops the preparation. The first version passed a wrong type to `cvtColor`.
- `requirements.txt` had no `tensorboard`, which the training script imports. The dependencies are now in `pyproject.toml`, and the random seed
  is set.

### Added

- A light network on 21 hand points, with the points of all gestures in `data/points.npz`.
- `results/test_predictions.csv` with every answer, and `results/README.md` with tables counted from it: intervals drawn over people, accuracy
  of every person, gesture and doubtful recording. The tests count them again.
- An animation of the hand with the answer of the network after every frame, and `notebooks/tour.ipynb`.
- `python -m gestures live`, not tested with a camera.
- README in English and Polish.

## [0.1.0] - 2025-11-19

- Scripts of the engineering thesis: cutting gestures out of the videos, loading, the network, training.
