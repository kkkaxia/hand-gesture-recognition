"""Cuts the gestures out of the videos: small frames for the video network, hand points for the light one.

Half of the recordings have gaps: the camera lost some frames. In most of them a lost frame still has its number in the
lists of gestures, so counting the pictures would drift, and frames are found by their time. In four recordings of one
person the lists count the pictures in the file. The lists cover a recording to its end, so the last number tells which.
"""

from __future__ import annotations

import hashlib
import urllib.request
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .annotations import Gesture, frame_numbers

HEIGHT, WIDTH = 128, 171  # the usual size before cropping to 112x112
QUALITY = 95
LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
LANDMARKER_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"


def require(files: list[Path], what: str, hint: str) -> None:
    """Stop with one sentence, before any long work, when some of the files are not there."""
    missing = [path for path in files if not path.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(files)} {what} are missing, for example {missing[0]}. {hint}")


def require_videos(videos: Path, names: list[str]) -> None:
    require([videos / f"{name}.avi" for name in names], "videos", "Where to get them: data/README.md")


def frame_times(video: Path) -> np.ndarray:
    """For every picture in the file, its place in the recording: 0, 1, 3, ... when picture 2 was lost."""
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise FileNotFoundError(video)
    rate, times = capture.get(cv2.CAP_PROP_FPS), []
    while capture.grab():
        times.append(round(capture.get(cv2.CAP_PROP_POS_MSEC) * rate / 1000))
    capture.release()
    return np.array(times)


def pictures_for(times: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Which picture was on the screen at every wanted frame. A lost frame shows the one before it."""
    return np.maximum(np.searchsorted(times, wanted, side="right") - 1, 0)


def numbering(pictures: int, length: int, last: int) -> str:
    """How the list of one recording numbers the frames. Decided from three numbers, the same way for everybody.

    `pictures` are in the file, `length` counts the lost ones too, `last` is the last number in the list.
    """
    if last not in (pictures, length):
        return "not confirmed"  # the list was made for a shorter version of the recording; read by time
    if pictures == length:
        return "nothing lost"
    return "by picture" if last == pictures else "by time"


def places(times: np.ndarray, last: int) -> np.ndarray:
    """The number that the list gives to every picture."""
    by_picture = numbering(len(times), int(times[-1]) + 1, last) == "by picture"
    return np.arange(len(times)) if by_picture else times


def read_frames(video: Path, wanted: set[int], last: int) -> dict[int, np.ndarray]:
    """Frames with the given numbers, counted from 0, in BGR.

    The file is read from the start, because jumping to a frame is not exact.
    """
    numbers = np.array(sorted(wanted))
    pictures = pictures_for(places(frame_times(video), last), numbers)
    needed = dict(zip(numbers.tolist(), pictures.tolist(), strict=True))
    chosen = set(needed.values())
    capture, pictures = cv2.VideoCapture(str(video)), {}
    for k in range(max(chosen) + 1):
        capture.grab()
        if k in chosen:
            pictures[k] = capture.retrieve()[1]
    capture.release()
    return {number: pictures[k] for number, k in needed.items()}


def save_strip(path: Path, frames: list[np.ndarray]) -> None:
    """All frames of a gesture under each other in one JPEG: one file to open instead of 32."""
    small = [cv2.resize(f, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA) for f in frames]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack(small), [cv2.IMWRITE_JPEG_QUALITY, QUALITY])


def load_strip(path: Path) -> np.ndarray:
    """Frames x height x width x RGB."""
    strip = cv2.imread(str(path))
    if strip is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(strip, cv2.COLOR_BGR2RGB).reshape(-1, HEIGHT, WIDTH, 3)


def landmarker(work: Path):
    """MediaPipe model that finds 21 points of one hand in a single picture."""
    from mediapipe.tasks.python import BaseOptions, vision

    path = work / "hand_landmarker.task"
    if not path.exists():
        work.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(LANDMARKER_URL).read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != LANDMARKER_SHA256:
        raise ValueError(f"unexpected checksum: {path}")
    return vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(path)), num_hands=1)
    )


def find_points(model, frame: np.ndarray) -> np.ndarray:
    """21 points (x, y) as a share of the width and the height, or NaN when no hand is found."""
    import mediapipe as mp

    found = model.detect(mp.Image(mp.ImageFormat.SRGB, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))).hand_landmarks
    if not found:
        return np.full((21, 2), np.nan, dtype=np.float32)
    return np.array([(p.x, p.y) for p in found[0]], dtype=np.float32)


def prepare(gestures: list[Gesture], last: dict[str, int], videos: Path, work: Path) -> int:
    """Write what is still missing and return the number of videos done now."""
    by_video = defaultdict(list)
    for gesture in gestures:
        by_video[gesture.video].append(gesture)
    left = [video for video in sorted(by_video) if not (work / "points" / f"{video}.npz").exists()]
    if not left:
        return 0
    require_videos(videos, left)
    model = landmarker(work)
    for video in left:
        items = by_video[video]
        numbers = {g.clip: frame_numbers(g) for g in items}
        frames = read_frames(videos / f"{video}.avi", {int(n) for ns in numbers.values() for n in ns}, last[video])
        points = {n: find_points(model, frame) for n, frame in frames.items()}
        for clip, ns in numbers.items():
            save_strip(work / "clips" / f"{clip}.jpg", [frames[n] for n in ns])
        out = work / "points" / f"{video}.npz"  # written last: a video with this file is finished
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **{clip: np.stack([points[n] for n in ns]) for clip, ns in numbers.items()})
    return len(left)


def collect_points(work: Path, gestures: list[Gesture]) -> dict[str, np.ndarray]:
    """Points of all gestures, frames x 21 x 2 each."""
    files = {video: np.load(work / "points" / f"{video}.npz") for video in {g.video for g in gestures}}
    return {g.clip: files[g.video][g.clip] for g in gestures}
