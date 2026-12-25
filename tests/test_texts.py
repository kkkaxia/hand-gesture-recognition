"""The numbers written in the two READMEs must be the saved ones."""

import json
from statistics import mean

import pytest

from gestures import report
from gestures.__main__ import RESULTS, ROOT
from gestures.annotations import VALIDATION_PEOPLE

SUMMARY = report.load(RESULTS / "summary.json")
METHODS = SUMMARY["methods"]


def percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def polish(text: str) -> str:
    return text.replace(".", ",").replace(" to ", " do ")


def text_of(name: str) -> str:
    return " ".join((ROOT / name).read_text(encoding="utf-8").replace("**", "").split())


def numbers() -> dict[str, tuple[str, str]]:
    """What the English and the Polish README have to say."""
    both = {}
    for name in ("clip", "points", "together"):
        row = METHODS[name]
        text = f"| {percent(row['accuracy'])} | {percent(row['interval'][0])} to {percent(row['interval'][1])} |"
        both[f"table, {name}"] = text
    both["length"] = f"| {percent(SUMMARY['length_only'])} |"
    both["most common"] = f"| {percent(SUMMARY['most_common_gesture'])} |"
    for name in ("clip", "points"):
        people = METHODS[name]["people"].values()
        both[f"people, {name}"] = f"{percent(min(people))} to {percent(max(people))}"
    result = {name: (text, polish(text)) for name, text in both.items()}

    kept = SUMMARY["without_unconfirmed_recordings"]
    before, after = (
        kept[rule]["methods"]["clip"]["accuracy"] for rule in ("rule_before_the_test", "rule_after_the_test")
    )
    result["rules"] = (
        f"Without them the accuracy is {percent(after)}.",
        f"Bez nich dokładność wynosi {polish(percent(after))}.",
    )
    result["rule before"] = (f"gives {percent(before)}", f"daje {polish(percent(before))}")

    frame, label = (SUMMARY["differences"][f"clip - {name}"] for name in ("frame", "label"))
    low, high = frame["interval"]
    result["every frame"] = (
        f"costs the video network {frame['points']:.1f} points (95% interval {low:.1f} to {high:.1f}",
        polish(f"kosztują sieć wideo {frame['points']:.1f} punktu (przedział 95% od {low:.1f} to {high:.1f}"),
    )
    assert label["points"] < 0 and label["verdict"] == "within noise"
    result["label"] = (
        f"{-label['points']:.1f} points in favour of the mistake",
        polish(f"{-label['points']:.1f} punktu na korzyść błędu"),
    )
    sides = SUMMARY["differences_left_right"]["points - points_label"]
    low, high = sides["interval"]
    result["throws to the sides"] = (
        f"costs {sides['points']:.1f} points on the throws to the sides ({low:.1f} to {high:.1f})",
        polish(f"kosztuje {sides['points']:.1f} punktu na machnięciach w bok (od {low:.1f} to {high:.1f})"),
    )

    splits = report.load(RESULTS / "splits.json")
    seen, new = percent(mean(splits["new clips"])), percent(mean(splits["new people"]))
    result["people already seen"] = (f"it got {seen}, and on new people {new}",
                                     f"miała {polish(seen)}, a na nowych osobach {polish(new)}")  # fmt: skip

    first = report.load(RESULTS / "first_version.json")
    others, four = first["others"], first["numbered by picture"]
    late, early = others["pictures late"]["1"], four["pictures late"]["-44"] + four["pictures late"]["-45"]
    result["one frame late"] = (
        f"{late} of {others['gestures']} gestures from {others['recordings']} recordings",
        f"{late} z {others['gestures']} gestów z {others['recordings']} nagrań",
    )
    result["too early"] = (
        f"{early} of {four['gestures']} gestures cut 44 or 45",
        f"{early} z {four['gestures']} gestów wyciętych o 44 lub 45",
    )

    beyond = [
        r["after_the_list"] for r in report.load(RESULTS / "recordings.json")["not_confirmed_recordings"].values()
    ]
    left_out = kept["rule_after_the_test"]["recordings_left_out"]
    result["short lists"] = (
        f"In {len(beyond)} recordings, {left_out} of them in the test, the list of gestures ends {min(beyond)} to "
        f"{max(beyond)} frames",
        f"W {len(beyond)} nagraniach, w tym w {left_out} testowych, lista gestów kończy się od {min(beyond)} do "
        f"{max(beyond)} klatek",
    )
    return result


@pytest.mark.parametrize(("english", "polish_text"), numbers().values(), ids=numbers())
def test_readme_has_the_saved_numbers(english, polish_text):
    assert english in text_of("README.md")
    assert polish_text in text_of("README.pl.md")


def test_the_main_number_is_the_video_network_alone():
    main = percent(METHODS["clip"]["accuracy"])
    for name, number in (("README.md", main), ("README.pl.md", polish(main))):
        lead = (ROOT / name).read_text(encoding="utf-8").split("\n# ")[1].split("<img")[0]
        assert number in lead
        assert lead.count("**") == 2  # one number stands out


def test_speed_and_size_are_the_saved_ones():
    speed = json.loads((RESULTS / "speed.json").read_text(encoding="utf-8"))
    times, sizes = speed["milliseconds"], speed["parameters"]
    assert round(times["video network, mps"]) == 42
    assert round(times["hand points in 32 frames, cpu"], -1) == 230
    assert times["point network, cpu"] < 1
    assert (round(sizes["video network"] / 1e6, 1), round(sizes["point network"] / 1e6, 2)) == (33.2, 0.33)


def test_seven_people_choose_the_epoch():
    assert VALIDATION_PEOPLE == 7
