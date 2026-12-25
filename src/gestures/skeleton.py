"""Draws a hand from its 21 points. No picture of a person is needed."""

from __future__ import annotations

import numpy as np

from . import style as kz
from .points import ASPECT, fill_gaps

FINGERS = [(0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (0, 17, 18, 19, 20)]
PALM = (5, 9, 13, 17)
INDEX_TIP = 8


def hand(ax, xy: np.ndarray, color: str = kz.INK, width: float = 2.0, alpha: float = 1.0, dots: bool = True) -> None:
    """One hand, 21 points (x, y)."""
    for line in (*FINGERS, PALM):
        ax.plot(*xy[list(line)].T, color=color, linewidth=width, alpha=alpha, solid_capstyle="round", zorder=3)
    if dots:
        ax.plot(*xy.T, "o", color=kz.PAPER, markeredgecolor=color, markeredgewidth=width * 0.6,
                markersize=width * 1.9, alpha=alpha, zorder=4)  # fmt: skip


def motion(ax, points: np.ndarray, phases: int = 5, width: float = 1.8) -> None:
    """A gesture in one picture: pale hands are earlier, the line is the path of the index finger tip."""
    xy = fill_gaps(points)[0] * (ASPECT, 1)
    for i, k in enumerate(np.linspace(0, len(xy) - 1, phases).round().astype(int)):
        last = i == phases - 1
        hand(ax, xy[k], kz.INK if last else kz.SERIES[0], width, 1.0 if last else 0.12 + 0.13 * i, dots=last)
    ax.plot(*xy[:, INDEX_TIP].T, color=kz.SERIES[1], linewidth=width, zorder=5)
    ax.plot(*xy[-1, INDEX_TIP], "o", color=kz.SERIES[1], markersize=width * 3, zorder=6)
    fit(ax, xy)


def fit(ax, xy: np.ndarray, margin: float = 0.08) -> None:
    """Square view around all the points, with y growing downwards as in a picture."""
    low, high = xy.reshape(-1, 2).min(0), xy.reshape(-1, 2).max(0)
    half, (x, y) = (high - low).max() / 2 * (1 + 2 * margin), (low + high) / 2
    ax.set(xlim=(x - half, x + half), ylim=(y + half, y - half), aspect="equal")
