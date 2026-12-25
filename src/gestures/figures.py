"""Figures of the README, drawn from the saved answers and the hand points."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from . import metrics, points, report, skeleton
from . import style as kz
from .annotations import Gesture
from .labels import CODES, INDEX, NAMES

SHOWN_VIDEO = "1CV12_21_R_#109"  # a test video in which the hand is visible in nearly every frame


def shown(splits: dict[str, list[Gesture]]) -> dict[str, Gesture]:
    """The first example of every gesture in one test video."""
    items = [g for g in splits["test"] if g.video == SHOWN_VIDEO]
    return {code: next(g for g in items if g.label == INDEX[code]) for code in CODES}


def gestures(path: Path, clips: dict[str, np.ndarray], splits: dict[str, list[Gesture]]) -> None:
    fig, axes = plt.subplots(3, 5, figsize=(13.6, 9), gridspec_kw={"hspace": 0.24, "wspace": 0.08})
    for ax, (code, gesture) in zip(axes.flat, shown(splits).items(), strict=False):
        skeleton.motion(ax, clips[gesture.clip])
        kz.frame(ax)
        kz.tag(ax, NAMES[code])
    for ax in axes.flat[len(CODES) :]:
        ax.set_axis_off()
    legend = "dark hand: end of the gesture\npale hands: earlier\norange: path of the tip\nof the index finger"
    axes.flat[13].text(0.08, 0.95, legend, va="top", fontsize=12, color=kz.MUTED, linespacing=1.6)
    kz.heading(
        fig,
        "Thirteen gestures of one person the networks have never seen",
        "21 hand points found by MediaPipe. The camera faces the person, so their left is on the right",
        x=axes[0, 0].get_position().x0,
        y=0.93,
    )
    kz.save(fig, path)


def confusion(path: Path, runs: list[metrics.Predictions]) -> None:
    counts = report.table(runs)
    share = 100 * counts / counts.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(11, 8.6))
    ax.imshow(share, cmap=kz.SEQUENTIAL, vmin=0, vmax=100)
    for i, j in np.ndindex(share.shape):
        if round(share[i, j]) >= 1:
            ax.text(j, i, f"{share[i, j]:.0f}", ha="center", va="center_baseline", fontfamily=kz.MONO,
                    fontsize=10.5, color=kz.PAPER if share[i, j] > 45 else kz.INK)  # fmt: skip
    names = [NAMES[c] for c in CODES]
    ax.set_xticks(range(len(names)), names, rotation=40, ha="right", rotation_mode="anchor", color=kz.INK)
    ax.set_yticks(range(len(names)), names, color=kz.INK)
    ax.set(xlabel="answer of the network", ylabel="performed gesture")
    ax.spines[:].set_visible(False)
    wrong = [(i, j) for i, j in np.ndindex(share.shape) if i != j]
    i, j = max(wrong, key=lambda cell: counts[cell])
    a, b = max(wrong, key=lambda cell: share[cell])
    kz.title(
        ax,
        f"The most frequent mistake is {names[i]} taken for {names[j]}",
        f"{counts[i, j]} of {counts[i].sum()} cases. By share: {names[a]} taken for {names[b]}, "
        f"{counts[a, b]} of {counts[a].sum()}. Numbers are % of a row",
    )
    kz.save(fig, path)


METHOD_NAMES = {
    "": "one change per clip,\nmirror swaps the label",
    "label": "one change per clip,\nlabel stays",
    "frame": "every frame changed\non its own, label stays",
}
NETWORKS = {"clip": "video network", "points": "hand points"}


def mistakes(path: Path, summary: dict) -> None:
    """Accuracy of the three ways of augmentation for both networks, and only for throw left and throw right."""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.2), gridspec_kw={"wspace": 0.08, "hspace": 0.32})
    for row, network in zip(axes, NETWORKS, strict=True):
        for ax, key, subject in zip(
            row, ("accuracy", "left_right_recall"), ("all 13 gestures", "throw left and throw right"), strict=True
        ):
            for y, variant in enumerate(METHOD_NAMES):
                name = {"clip": variant or "clip", "points": f"points_{variant}".rstrip("_")}[network]
                value = 100 * summary["methods"][name][key]
                ax.barh(y, value, height=0.56, color=kz.SERIES[1] if variant else kz.SERIES[0])
                ax.text(value + 1.2, y, f"{value:.1f}%", va="center_baseline", fontfamily=kz.MONO, fontsize=11)
            ax.set(xlim=(0, 112), xticks=[], yticks=[])
            ax.invert_yaxis()
            ax.spines[:].set_visible(False)
            ax.set_title(f"{NETWORKS[network]}, {subject}", loc="left", fontsize=12, color=kz.MUTED)
        row[0].set_yticks(range(len(METHOD_NAMES)), METHOD_NAMES.values(), color=kz.INK, fontsize=11)
    repeats, light = len(summary["repeats"]["clip"]), len(summary["methods"]["points"]["runs"])
    video = "One run" if repeats == 1 else "The first run"
    note = f"{video} of every video network, mean of {light} runs of every light one"
    lost = summary["differences"]["clip - frame"]["points"]
    kz.heading(fig, f"Changing every frame on its own costs the video network {lost:.0f} points",
               f"Recognised gestures of 13 new people. {note}",
               x=0.0, y=0.96)  # fmt: skip
    kz.save(fig, path)


def people(path: Path, summary: dict) -> None:
    video, light = (summary["methods"][name]["people"] for name in ("clip", "points"))
    order = metrics.ranking(video)[::-1]
    fig, ax = plt.subplots(figsize=(10, 5.4))
    for y, person in enumerate(order):
        a, b = 100 * video[person], 100 * light[person]
        ax.plot([a, b], [y, y], color=kz.QUIET, linewidth=2.5, zorder=1)
        ax.plot(b, y, "o", color=kz.SERIES[1], markersize=10)
        ax.plot(a, y, "o", color=kz.SERIES[0], markersize=10)
    ax.set_yticks(range(len(order)), [f"person {len(order) - i}" for i in range(len(order))], color=kz.INK)
    ax.set_xlabel("recognised gestures, %")
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    top = len(order) - 1
    for value, color, name in ((video, kz.SERIES[0], "video network"), (light, kz.SERIES[1], "hand points")):
        ax.annotate(name, (100 * value[order[-1]], top), xytext=(0, 12), textcoords="offset points",
                    ha="center", color=color, fontweight="semibold")  # fmt: skip
    kz.title(
        ax, "The result depends on the person", "Accuracy for each of the 13 people in the test, about 85 gestures each"
    )
    kz.save(fig, path)


def draw_all(root: Path, splits: dict[str, list[Gesture]]) -> None:
    kz.use()
    out = root / "docs" / "figures"
    summary = report.load(root / "results" / "summary.json")
    runs = report.grouped(metrics.load(root / "results" / "test_predictions.csv"))
    gestures(out / "gestures.png", points.unpack(root / "data" / "points.npz"), splits)
    confusion(out / "confusion.png", runs["clip"][:1])  # the run that gives the main number
    mistakes(out / "mistakes.png", summary)
    people(out / "people.png", summary)
