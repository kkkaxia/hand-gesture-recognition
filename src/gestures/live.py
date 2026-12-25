"""Names gestures in front of the camera.

The network was trained on gestures cut out by hand and has no answer "no gesture". Here it sees a moving window,
so an uncertain answer is not shown.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.transforms.v2 import functional as F

from .annotations import FRAMES
from .clips import CROP, to_input
from .labels import CODES, NAMES
from .network import GestureNet, device
from .prepare import HEIGHT, WIDTH, require
from .training import autocast

WINDOW = 64  # camera frames, about two seconds; half of the short gestures last less than that
EVERY = 8  # new answer after so many frames
CERTAIN = 0.7


def window_input(frames: list[np.ndarray]) -> torch.Tensor:
    """The last camera frames (BGR) as one input of the network, prepared as in training."""
    chosen = np.linspace(0, len(frames) - 1, FRAMES, dtype=int)
    small = [cv2.resize(frames[i], (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)[..., ::-1] for i in chosen]
    clip = torch.from_numpy(np.stack(small)).permute(0, 3, 1, 2).float() / 255
    return to_input(F.center_crop(clip, [CROP, CROP])).unsqueeze(0)


@torch.inference_mode()
def answer(model: torch.nn.Module, frames: list[np.ndarray], where: torch.device) -> str:
    """Name and probability, or nothing when the network is not certain."""
    with autocast(where):
        scores = model(window_input(frames).to(where))
    chance, label = scores.float().softmax(1)[0].cpu().max(0)
    return f"{NAMES[CODES[int(label)]]}  {float(chance):.2f}" if chance >= CERTAIN else ""


def watch(weights: Path, camera: int = 0) -> None:
    require([weights], "files with weights", "Run `python -m gestures train` first.")
    try:
        cv2.namedWindow("gestures")
    except cv2.error:
        raise SystemExit("this OpenCV cannot open a window. Install only `.[video]` in a new environment.") from None
    where = device()
    model = GestureNet(pretrained=False)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.to(where).eval()
    capture = cv2.VideoCapture(camera)
    if not capture.isOpened():
        raise SystemExit(f"camera {camera} cannot be opened")
    frames, text, count = deque(maxlen=WINDOW), "", 0
    while cv2.waitKey(1) != 27:  # Esc
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
        count += 1
        if len(frames) == WINDOW and count % EVERY == 0:
            text = answer(model, list(frames), where)
        view = cv2.flip(frame, 1)  # people expect to see themselves as in a mirror
        cv2.putText(view, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (33, 162, 255), 2, cv2.LINE_AA)
        cv2.imshow("gestures", view)
    capture.release()
    cv2.destroyAllWindows()
