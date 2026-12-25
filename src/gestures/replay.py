"""An animation: a hand in motion and what the network thinks after every frame.

The network was trained on whole gestures. Here it gets the first k frames, stretched to 32, so the answers
at the beginning are guesses. After the last frame the answer is the same as in the test.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from . import points, skeleton
from . import style as kz
from .annotations import FRAMES, Gesture
from .labels import CODES, NAMES

SIZE = (900, 440)
FRAME_MS, HOLD_MS = 80, 1900
COLOURS = 40


def beginnings(count: int = FRAMES) -> np.ndarray:
    """For every k: which frames stand for a gesture that has shown only its first k frames."""
    return np.stack([np.linspace(0, k, count, dtype=int) for k in range(count)])


def record(model, work: Path, gestures: list[Gesture], where) -> list[dict]:
    """Probabilities after every frame of the chosen gestures."""
    import torch

    from .clips import Clips
    from .training import autocast

    result = []
    for (clip, label), gesture in zip(Clips(work, gestures), gestures, strict=True):
        batch = torch.stack([clip[:, rows] for rows in beginnings()])
        with torch.inference_mode(), autocast(where):
            chances = torch.cat([model(part.to(where)).float().softmax(1).cpu() for part in batch.split(8)])
        result.append({"clip": gesture.clip, "performed": CODES[label], "chances": chances.numpy().round(3).tolist()})
    return result


def page(xy: np.ndarray, item: dict, k: int, note: str) -> Image.Image:
    """One picture: the hand at frame k on the left, the three likeliest answers on the right."""
    performed, chances = item["performed"], np.array(item["chances"][k])
    finished = k == len(xy) - 1
    fig = Figure(figsize=(SIZE[0] / 100, SIZE[1] / 100), dpi=100)
    canvas = FigureCanvasAgg(fig)  # exact size also on a screen with double density
    ax = fig.add_axes((0.03, 0.05, 0.42, 0.42 * SIZE[0] / SIZE[1]))
    skeleton.hand(ax, xy[k], width=2.2)
    ax.plot(*xy[: k + 1, skeleton.INDEX_TIP].T, color=kz.SERIES[1], linewidth=2)
    skeleton.fit(ax, xy)
    kz.frame(ax)
    kz.tag(ax, f"performed: {NAMES[performed]}")

    bars = fig.add_axes((0.5, 0.17, 0.46, 0.6))
    for y, label in enumerate(chances.argsort()[::-1][:3]):
        right = CODES[label] == performed
        bars.barh(y, 1, height=0.2, color=kz.GRID)
        bars.barh(y, chances[label], height=0.2, color=kz.SERIES[0] if right else kz.QUIET)
        bars.text(0, y - 0.17, NAMES[CODES[label]], va="bottom", fontsize=14, color=kz.INK if y == 0 else kz.MUTED)
        bars.text(1, y - 0.17, f"{100 * chances[label]:.0f}%", va="bottom", ha="right", fontsize=13, family=kz.MONO)
    bars.set(xlim=(0, 1), ylim=(2.3, -0.6))
    bars.set_axis_off()
    fig.text(0.5, 0.86, f"answer of the network after {k + 1} of {len(xy)} frames", fontsize=12, color=kz.MUTED)
    if finished:
        good = CODES[int(chances.argmax())] == performed
        text, colour = ("right answer", kz.SERIES[0]) if good else ("wrong answer", kz.SERIES[1])
        fig.text(0.5, 0.095, text, fontsize=15, fontweight="semibold", color=colour)
    fig.text(0.5, 0.025, note, fontsize=10.5, color=kz.MUTED)
    canvas.draw()
    return Image.fromarray(np.asarray(canvas.buffer_rgba())[..., :3].copy())


def animate(path: Path, clips: dict[str, np.ndarray], items: list[dict], note: str) -> None:
    """Starts with the finished first gesture, so that the file also makes sense as a still picture."""
    scenes = []
    for item in items:
        xy = points.fill_gaps(clips[item["clip"]])[0] * (points.ASPECT, 1)
        scenes.append([page(xy, item, k, note) for k in range(len(xy))])
    first = scenes[0]
    pages, times = [first[-1]], [HOLD_MS]
    for scene in scenes[1:]:
        pages += scene
        times += [FRAME_MS] * (len(scene) - 1) + [HOLD_MS]
    pages += first[:-1]
    times += [FRAME_MS] * (len(first) - 1)
    samples = Image.fromarray(np.hstack([np.asarray(p) for p in pages[:: len(pages) // 8]]))
    palette = samples.quantize(COLOURS)  # the same colours in every picture, otherwise the background flickers
    small = [p.quantize(palette=palette, dither=Image.Dither.NONE) for p in pages]
    path.parent.mkdir(parents=True, exist_ok=True)
    small[0].save(path, save_all=True, append_images=small[1:], duration=times, loop=0, optimize=True)
