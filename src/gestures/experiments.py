"""Side questions: what a careless split would have shown, how long an answer takes, where the first version cut."""

from __future__ import annotations

import time
from pathlib import Path
from statistics import median

import cv2
import numpy as np
import torch

from . import network, points
from .annotations import VALIDATION_PEOPLE, Gesture, frame_numbers
from .prepare import find_points, frame_times, landmarker, numbering, pictures_for, places, read_frames, require_videos
from .training import autocast

NUMBERED_BY_PICTURE = "1CM1_4_R"  # the lists of these four recordings count pictures, the other lists count time


def compare_splits(clips: dict[str, np.ndarray], known: list[Gesture], repeats: int = 5) -> dict[str, list[float]]:
    """Accuracy of the light method when new people, or only new clips of known people, are held out.

    Uses the 37 training people. Both ways hold out the same number of clips.
    """
    x, y = np.stack([clips[g.clip] for g in known]), np.array([g.label for g in known])
    owner = np.array([g.person for g in known])
    people = np.unique(owner)
    result: dict[str, list[float]] = {"new people": [], "new clips": []}
    for seed in range(repeats):
        rng = np.random.default_rng(seed)
        by_person = np.isin(owner, rng.choice(people, VALIDATION_PEOPLE, replace=False))
        by_clip = rng.permutation(by_person)
        for name, held_out in (("new people", by_person), ("new clips", by_clip)):
            model = points.train(x[~held_out], y[~held_out], seed)
            share = float((points.predict(model, x[held_out]).argmax(1) == y[held_out]).mean())
            result[name].append(share)
            print(f"{name}, repeat {seed}: {share:.4f}", flush=True)
    return result


def _milliseconds(work, repeats: int) -> float:
    work()  # the first call compiles and fills caches
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        work()
        times.append(1000 * (time.perf_counter() - start))
    return median(times)


@torch.inference_mode()
def speed(videos: Path, work: Path, gesture: Gesture, last: int, repeats: int = 20) -> dict:
    """Median time of one answer, from 32 frames to probabilities. Reading the video is not counted."""
    require_videos(videos, [gesture.video])
    result: dict = {"milliseconds": {}, "parameters": {}}
    clip = torch.zeros(1, 3, 32, 112, 112)
    for where in {torch.device("cpu"), network.device()}:
        model = network.GestureNet(pretrained=False).to(where).eval()

        def answer(model=model, where=where) -> None:
            with autocast(where):
                model(clip.to(where)).float().cpu()

        result["milliseconds"][f"video network, {where.type}"] = _milliseconds(answer, repeats)
    result["parameters"]["video network"] = sum(p.numel() for p in model.parameters())

    small, finder = points.PointNet().eval(), landmarker(work)
    numbers = frame_numbers(gesture)
    frames = read_frames(videos / f"{gesture.video}.avi", set(numbers.tolist()), last)
    pictures = [frames[n] for n in numbers]
    hand = np.stack([find_points(finder, picture) for picture in pictures])
    result["milliseconds"]["hand points in 32 frames, cpu"] = _milliseconds(
        lambda: [find_points(finder, picture) for picture in pictures], repeats
    )
    result["milliseconds"]["point network, cpu"] = _milliseconds(lambda: points.predict(small, hand[None]), repeats)
    result["parameters"]["point network"] = sum(p.numel() for p in small.parameters())
    return result


def recordings(videos: Path, last: dict[str, int]) -> dict:
    """How every list numbers the frames, and how many frames the camera lost. The gestures are not looked at."""
    require_videos(videos, sorted(last))
    kinds: dict[str, dict] = {}
    beyond = {}
    for video in sorted(last):
        times = frame_times(videos / f"{video}.avi")
        length = int(times[-1]) + 1
        kind = numbering(len(times), length, last[video])
        kinds.setdefault(kind, {})[video] = length - len(times)
        if kind == "not confirmed":
            beyond[video] = {"after_the_list": length - last[video], "lost": length - len(times)}
    counts = {kind: {"recordings": len(lost), "most_lost_frames": max(lost.values())} for kind, lost in kinds.items()}
    return {**counts, "not_confirmed_recordings": beyond}


def seek_offset(video: Path, gestures: list[Gesture], last: int) -> list[int]:
    """How many pictures too late the first version started every gesture. It asked OpenCV to jump to `start`."""
    capture, small = cv2.VideoCapture(str(video)), []
    while (read := capture.read())[0]:
        small.append(cv2.resize(read[1], (80, 60), interpolation=cv2.INTER_AREA).astype(np.int16))
    pictures, place = np.stack(small), places(frame_times(video), last)
    offsets = []
    for gesture in gestures:
        capture = cv2.VideoCapture(str(video))
        capture.set(cv2.CAP_PROP_POS_FRAMES, gesture.start)
        landed = cv2.resize(capture.read()[1], (80, 60), interpolation=cv2.INTER_AREA)
        found = int(np.abs(pictures - landed).mean((1, 2, 3)).argmin())
        offsets.append(found - int(pictures_for(place, np.array([gesture.start - 1]))[0]))
    return offsets


def first_version(videos: Path, gestures: list[Gesture], last: dict[str, int], others: int = 20) -> dict:
    """The start of gestures in the four recordings numbered by picture and in some of the others."""
    names = sorted({g.video for g in gestures})
    require_videos(videos, names)
    by_picture = [v for v in names if v.startswith(NUMBERED_BY_PICTURE)]
    rest = [v for v in names if v not in by_picture]
    result: dict = {"opencv": cv2.__version__}
    for kind, chosen in (("numbered by picture", by_picture), ("others", rest[:: len(rest) // others][:others])):
        offsets = [
            offset
            for video in chosen
            for offset in seek_offset(videos / f"{video}.avi", [g for g in gestures if g.video == video], last[video])
        ]
        counts = {str(k): offsets.count(k) for k in sorted(set(offsets))}
        result[kind] = {"recordings": len(chosen), "gestures": len(offsets), "pictures late": counts}
    return result
