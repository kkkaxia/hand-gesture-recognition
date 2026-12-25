"""Writes results/README.md: tables with all the numbers that do not fit in the main README."""

from __future__ import annotations

from .labels import CODES, NAMES
from .metrics import ranking

METHODS = {
    "clip": "video network",
    "label": "video network, a mirrored throw keeps its label",
    "frame": "video network, every frame changed on its own",
    "points": "hand points",
    "points_label": "hand points, a mirrored throw keeps its label",
    "points_frame": "hand points, every frame changed on its own",
    "together": "mean of the video network and hand points",
}


def percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def interval(pair: list[float]) -> str:
    return f"{percent(pair[0])} to {percent(pair[1])}"


def table(head: list[str], rows: list[list[str]]) -> str:
    lines = [head, ["---"] + ["---:"] * (len(head) - 1), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def write(summary: dict, recordings: dict) -> str:
    methods = {name: summary["methods"][name] for name in METHODS}
    kept = summary["without_unconfirmed_recordings"]
    video, light = methods["clip"], methods["points"]
    order = ranking(video["people"])
    differences = [
        [f"{METHODS[a]} against {METHODS[b]}", f"{row['points']:+.1f}",
         f"{row['interval'][0]:+.1f} to {row['interval'][1]:+.1f}", row["verdict"]]
        for (a, b), row in ((key.split(" - "), row) for key, row in summary["differences"].items())
    ]  # fmt: skip
    gestures = summary["test_gestures"]
    others = summary["together_with_every_run_of_hand_points"]
    unsure = recordings["not_confirmed_recordings"]
    beyond = [row["after_the_list"] for row in unsure.values()]
    before, after = kept["rule_before_the_test"], kept["rule_after_the_test"]
    return f"""# Results

Written by `python -m gestures report` from the answers in [`test_predictions.csv`](test_predictions.csv).
The tests count them again.

All numbers are for {gestures} gestures of {summary["test_people"]} people who are in no training or validation
clip. An interval holds 95% of 10 000 results counted after drawing the people again. It says how much the result
depends on who is in the test, not on the random start of the training.

## Accuracy

{
        table(
            ["method", "runs", "accuracy", "95% interval", "mean recall", "throw left and right"],
            [
                [
                    METHODS[name],
                    str(len(m["runs"])),
                    percent(m["accuracy"]),
                    interval(m["interval"]),
                    percent(m["mean_recall"]),
                    percent(m["left_right_recall"]),
                ]
                for name, m in methods.items()
            ],
        )
    }

The most common gesture is {percent(summary["most_common_gesture"])} of the test, and a guess made only from how
long a gesture lasts is right in {percent(summary["length_only"])} of cases.

The last row takes the first run of both networks. With the other runs of the network on hand points the mean of the
two gives {percent(min(others))} to {percent(max(others))}.

## Runs of the video network

The first run gives every number on this page. The other runs, when there are any, have the same settings and another
random start. They show how much the result moves.

{
        table(
            ["random changes", "accuracy of every run"],
            [
                [METHODS[name], ", ".join(percent(value) for value in values)]
                for name, values in summary["repeats"].items()
            ],
        )
    }

## Differences

On the same gestures, in percentage points. An interval that contains zero is within noise.

{table(["compared", "difference", "95% interval", "verdict"], differences)}

## Without the recordings with uncertain numbering

In {len(beyond)} of the 200 recordings the list of gestures was made for a shorter version of the file: it ends
{min(beyond)} to {max(beyond)} frames before the end. Nothing in the file says where the missing frames were, so the
gestures may be cut too early or too late. {after["recordings_left_out"]} of these recordings are in the test. They stay
in the main result, and the two columns on the right show the accuracy without them.

The rule for leaving them out was corrected after the test. The first one, written down before, took only recordings
that had also lost camera frames, {
        before["recordings_left_out"]
    } in the test. Two recordings with a low accuracy then led to a closer
look at the lists, and {
        after["recordings_left_out"] - before["recordings_left_out"]
    } more turned out to have the same problem. Both rules use only the numbers of
frames, and both columns come from the saved answers, the networks were not run again.

{
        table(
            [
                "method",
                "all recordings",
                f"rule before the test, without {before['recordings_left_out']}",
                f"rule after the test, without {after['recordings_left_out']}",
            ],
            [
                [
                    METHODS[name],
                    percent(methods[name]["accuracy"]),
                    percent(before["methods"][name]["accuracy"]),
                    percent(after["methods"][name]["accuracy"]),
                ]
                for name in METHODS
            ],
        )
    }

These are the recordings, with the number of frames after the end of the list:

{
        table(
            ["recording", "frames", "video network", "hand points"],
            [
                [
                    f"`{video}`",
                    str(unsure[video]["after_the_list"]),
                    percent(accuracy),
                    percent(kept["left_out"]["points"][video]),
                ]
                for video, accuracy in kept["left_out"]["clip"].items()
            ],
        )
    }

## People

{
        table(
            ["person", "video network", "hand points"],
            [[f"{i + 1}", percent(video["people"][p]), percent(light["people"][p])] for i, p in enumerate(order)],
        )
    }

## Gestures

Share of performed gestures that were recognised.

![Table of performed gestures and answers of the video network](../docs/figures/confusion.png)

{
        table(
            ["gesture", "video network", "hand points"],
            [[NAMES[code], percent(video["recall"][code]), percent(light["recall"][code])] for code in CODES],
        )
    }
"""
