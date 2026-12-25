"""Command line: prepare the videos, train, test, or watch the camera.

python -m gestures prepare --videos data/videos
python -m gestures train --run clip --seed 0
python -m gestures train-points
python -m gestures test
python -m gestures report
python -m gestures live
"""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

from . import annotations, report
from .labels import VARIANTS

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def parser() -> argparse.ArgumentParser:
    main = argparse.ArgumentParser(prog="python -m gestures", description=__doc__.splitlines()[0])
    main.add_argument("--work", type=Path, default=ROOT / "work", help="folder for frames, points and weights")
    commands = main.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="cut the gestures out of the videos")
    prepare.add_argument("--videos", type=Path, default=ROOT / "data" / "videos")
    prepare.add_argument("--part", default="1/1", help="e.g. 2/8: the second of eight parts")

    commands.add_parser("pack-points", help="write the hand points of all gestures to data/points.npz")

    train = commands.add_parser("train", help="train the video network")
    train.add_argument("--run", choices=list(VARIANTS), default="clip", help="how clips are augmented")
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--epochs", type=int, help="stop after so many epochs; run again to continue")

    points = commands.add_parser("train-points", help="train the small network on hand points")
    points.add_argument("--seeds", type=int, default=5)

    commands.add_parser("compare-splits", help="new people against new clips of known people")
    speed = commands.add_parser("speed", help="time of one answer")
    speed.add_argument("--videos", type=Path, default=ROOT / "data" / "videos")
    check = commands.add_parser("check-recordings", help="how the lists number the frames, and how many were lost")
    check.add_argument("--videos", type=Path, default=ROOT / "data" / "videos")
    first = commands.add_parser("first-version", help="where the first version started the gestures")
    first.add_argument("--videos", type=Path, default=ROOT / "data" / "videos")
    commands.add_parser("test", help="answers of every finished run for the 13 test people")
    replay = commands.add_parser("replay", help="answers after every frame, for the animation")
    replay.add_argument("clips", nargs="*", help="names of test gestures; the saved ones when empty")
    replay.add_argument("--weights", default="clip_0", help="name of a finished run")
    commands.add_parser("gif", help="draw docs/gestures.gif from the saved answers")
    commands.add_parser("report", help="count the numbers and draw the figures from the saved answers")
    live = commands.add_parser("live", help="name gestures seen by the camera")
    live.add_argument("--camera", type=int, default=0)
    live.add_argument("--weights", default="clip_0", help="name of a finished run")
    return main


def train(args, splits) -> None:
    import numpy as np
    import torch

    from . import clips, network, training

    data = clips.Clips(args.work, splits["train"], args.run, args.seed)
    validation = clips.Clips(args.work, splits["validation"])
    torch.manual_seed(args.seed)
    settings = training.Settings()
    folder = args.work / "runs" / f"{args.run}_{args.seed}"
    run = training.Run(folder, network.GestureNet(), settings, args.seed, network.device())
    run.resume()
    truth = np.array([g.label for g in splits["validation"]])
    left = settings.epochs - len(run.history)
    for _ in range(min(left, args.epochs or left)):
        print(folder.name, json.dumps(run.step(data, validation, truth)), flush=True)
    (folder / "history.json").write_text(json.dumps(run.history, indent=1), encoding="utf-8")


def train_points(args, splits) -> None:
    import numpy as np
    import torch

    from . import points

    packed = points.unpack(ROOT / "data" / "points.npz")
    known, checked = (np.stack([packed[g.clip] for g in splits[name]]) for name in ("train", "validation"))
    labels, truth = (np.array([g.label for g in splits[name]]) for name in ("train", "validation"))
    for variant, seed in product(VARIANTS, range(args.seeds)):
        name = "points" if variant == "clip" else f"points_{variant}"
        folder = args.work / "runs" / f"{name}_{seed}"
        model = points.train(known, labels, seed, variant)
        share = float((points.predict(model, checked).argmax(1) == truth).mean())
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), folder / "best.pt")
        (folder / "history.json").write_text(json.dumps([{"validation_accuracy": share}]), encoding="utf-8")
        print(f"{folder.name}: {share:.4f} on validation", flush=True)


def finished_runs(folder: Path, epochs: int, saved: list[str]) -> dict[str, list[dict]]:
    """Histories of the runs that can be tested. Stops when a run that has saved answers is not among them."""
    histories = {}
    for weights in sorted(folder.glob("*/best.pt")):
        name, path = weights.parent.name, weights.parent / "history.json"
        history = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        if history and (name.startswith("points") or len(history) >= epochs):
            histories[name] = history
        else:
            print(name, "is not finished, skipped", flush=True)
    if missing := sorted(set(saved) - set(histories)):
        raise SystemExit(f"The saved answers stay as they were. Not trained in {folder}: {', '.join(missing)}")
    return histories


def test(args, splits) -> None:
    """The only place where the answers for the test people are counted."""
    import numpy as np
    import torch

    from . import clips, metrics, network, points, training

    saved = list(metrics.load(RESULTS / "test_predictions.csv"))
    histories, answers = finished_runs(args.work / "runs", training.Settings().epochs, saved), {}
    where, packed = network.device(), points.unpack(ROOT / "data" / "points.npz")
    for name in histories:
        state = torch.load(args.work / "runs" / name / "best.pt", map_location="cpu", weights_only=True)
        if name.startswith("points"):
            model = points.PointNet()
            model.load_state_dict(state)
            answers[name] = points.predict(model, np.stack([packed[g.clip] for g in splits["test"]]))
        else:
            model = network.GestureNet(pretrained=False)
            model.load_state_dict(state)
            answers[name] = training.predict(model.to(where), clips.Clips(args.work, splits["test"]), where)
        print(name, "done", flush=True)
    metrics.save(RESULTS / "test_predictions.csv", splits["test"], answers)
    report.save(RESULTS / "training.json", histories)


def record_replay(args, splits) -> None:
    import torch

    from . import network, replay
    from .prepare import require

    path, where = RESULTS / "replay.json", network.device()
    names = args.clips or [item["clip"] for item in report.load(path)]
    by_name = {g.clip: g for g in splits["test"]}
    weights = args.work / "runs" / args.weights / "best.pt"
    require([weights], "files with weights", "Run `python -m gestures train` first.")
    model = network.GestureNet(pretrained=False)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    items = replay.record(model.to(where).eval(), args.work, [by_name[name] for name in names], where)
    path.write_text(json.dumps(items) + "\n", encoding="utf-8")


def draw_gif() -> None:
    from . import points, replay, style

    style.use()
    items, summary = report.load(RESULTS / "replay.json"), report.load(RESULTS / "summary.json")
    share, count = summary["methods"]["clip"]["accuracy"], summary["test_gestures"]
    note = f"the whole test: {100 * share:.1f}% of {count} gestures right"
    replay.animate(ROOT / "docs" / "gestures.gif", points.unpack(ROOT / "data" / "points.npz"), items, note)


def main() -> None:
    args = parser().parse_args()
    splits = annotations.splits(ROOT / "data" / "annotations")
    if args.command == "prepare":
        from .prepare import prepare

        part, parts = map(int, args.part.split("/"))
        videos = set(sorted({g.video for items in splits.values() for g in items})[part - 1 :: parts])
        chosen = [g for items in splits.values() for g in items if g.video in videos]
        done = prepare(chosen, annotations.last_numbers(ROOT / "data" / "annotations"), args.videos, args.work)
        print(f"{done} videos cut, {len(videos) - done} were ready")
    elif args.command == "pack-points":
        from .points import pack
        from .prepare import collect_points

        pack(ROOT / "data" / "points.npz", collect_points(args.work, [g for items in splits.values() for g in items]))
    elif args.command == "train":
        train(args, splits)
    elif args.command == "train-points":
        train_points(args, splits)
    elif args.command == "compare-splits":
        from .experiments import compare_splits
        from .points import unpack

        known = splits["train"] + splits["validation"]
        report.save(RESULTS / "splits.json", compare_splits(unpack(ROOT / "data" / "points.npz"), known))
    elif args.command == "speed":
        from .experiments import speed as measure

        gesture = splits["train"][0]
        last = annotations.last_numbers(ROOT / "data" / "annotations")

        report.save(RESULTS / "speed.json", measure(args.videos, args.work, gesture, last[gesture.video]))
    elif args.command == "check-recordings":
        from .experiments import recordings

        last = annotations.last_numbers(ROOT / "data" / "annotations")
        report.save(RESULTS / "recordings.json", recordings(args.videos, last))
    elif args.command == "first-version":
        from .experiments import first_version

        known = splits["train"] + splits["validation"]
        last = annotations.last_numbers(ROOT / "data" / "annotations")
        report.save(RESULTS / "first_version.json", first_version(args.videos, known, last))
    elif args.command == "test":
        test(args, splits)
    elif args.command == "replay":
        record_replay(args, splits)
    elif args.command == "gif":
        draw_gif()
    elif args.command == "report":
        from . import figures, page

        numbers = report.summary(RESULTS, splits)
        report.save(RESULTS / "summary.json", numbers)
        text = page.write(report.load(RESULTS / "summary.json"), report.load(RESULTS / "recordings.json"))
        (RESULTS / "README.md").write_text(text, encoding="utf-8")
        figures.draw_all(ROOT, splits)
    elif args.command == "live":
        from .live import watch

        watch(args.work / "runs" / args.weights / "best.pt", args.camera)


if __name__ == "__main__":
    main()
