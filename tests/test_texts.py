"""The numbers written in the two READMEs and in the changelog must be the saved ones."""

import re
from collections import Counter
from statistics import mean

import pytest

from gestures import annotations, metrics, report
from gestures.__main__ import RESULTS, ROOT
from gestures.annotations import FRAMES, VALIDATION_PEOPLE
from gestures.labels import CODES, NAMES

SUMMARY = report.load(RESULTS / "summary.json")
METHODS = SUMMARY["methods"]


def percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def polish(text: str) -> str:
    return re.sub(r"(?<=\d)\.(?=\d)", ",", text).replace(" to ", " do ")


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

    light = [METHODS[f"points{variant}"]["accuracy"] for variant in ("", "_label", "_frame")]
    clip = [METHODS[name]["accuracy"] for name in ("clip", "label", "frame")]
    a, b, c = map(percent, clip)
    result["alt text, video"] = (
        f"Video network: {a}, {b} with a kept label, {c} with every frame changed on its own.",
        polish(f"Sieć wideo: {a}, {b} ze starą etykietą, {c} przy zmianach osobno dla każdej klatki."),
    )
    a, b, c = map(percent, light)
    result["alt text, hand points"] = (f"Hand points: {a}, {b}, {c}", polish(f"Punkty dłoni: {a}, {b}, {c}"))
    good, bad = percent(clip[0]), percent(clip[2])
    result["alt text, banner"] = (f"right in {good} of cases", f"{polish(good)} poprawnych odpowiedzi")
    result["mistakes, every frame"] = (
        f"| {bad} instead of {good}, one run each",
        polish(f"| {bad} zamiast {good}, po jednym uruchomieniu"),
    )
    result["not the first version"] = (
        f"so {bad} is not its accuracy",
        f"więc {polish(bad)} to nie jest jej dokładność",
    )
    others = SUMMARY["together_with_every_run_of_hand_points"][1:]
    low, high = percent(min(others)), percent(max(others))
    result["together, other runs"] = (f"it is {low} to {high}", polish(f"wynosi od {low} to {high}"))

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


# https://gibranbenitez.github.io/IPN_Hand/Results
PUBLISHED = (73.1, 77.75, 83.59, 86.32)


def test_published_numbers():
    assert [round(100 * value, 2) for value in SUMMARY["published"].values()] == list(PUBLISHED)
    a, b, c, d = PUBLISHED
    for name, comma in (("README.md", False), ("README.pl.md", True)):
        for text in (f"| {a}%, {b}%, {c}% |", f"| {d}% |"):
            assert (polish(text.replace(", ", "; ")).replace("; ", ", ") if comma else text) in text_of(name)


def numbers_in(name: str) -> Counter:
    """Every number of the text and of the descriptions of pictures, without addresses."""
    text = re.sub(r'https?://\S+|src="\S+"|width="100%"', "", text_of(name))
    return Counter(number.replace(",", ".") for number in re.findall(r"\d+(?:[.,]\d+)?%?", text))


def test_both_readmes_have_the_same_numbers():
    """A number changed by hand in one language is noticed even in a sentence that no other test knows."""
    assert numbers_in("README.md") == numbers_in("README.pl.md")


def test_every_percentage_comes_from_the_results():
    def values(item):
        for value in item.values() if isinstance(item, dict) else item:
            if isinstance(value, dict | list):
                yield from values(value)
            elif isinstance(value, float):
                yield value

    splits = report.load(RESULTS / "splits.json")
    known = {percent(value) for value in values(SUMMARY)} | {percent(mean(runs)) for runs in splits.values()}
    known |= {f"{value}%" for value in PUBLISHED} | {"95%"}
    for name in ("README.md", "README.pl.md", "CHANGELOG.md"):
        assert {number for number in numbers_in(name) if number.endswith("%")} <= known, name


def test_changelog_has_the_saved_numbers():
    text = text_of("CHANGELOG.md")
    clip, label, frame = (percent(METHODS[name]["accuracy"]) for name in ("clip", "label", "frame"))
    lost = SUMMARY["differences"]["clip - frame"]["points"]
    before, after = (percent(METHODS[name]["left_right_recall"]) for name in ("points_label", "points"))
    first = report.load(RESULTS / "first_version.json")
    others, four = first["others"], first["numbered by picture"]
    early = four["pictures late"]["-44"] + four["pictures late"]["-45"]
    for sentence in (
        f"costs {lost:.1f} points on the {SUMMARY['test_gestures']} test gestures: {frame} before, {clip} after",
        f"so {frame} is not its accuracy",
        f"within noise ({label} before, {clip} after, one run each)",
        f"go from {before} to {after}, five runs each",
        f"{others['pictures late']['1']} of {others['gestures']} gestures checked in {others['recordings']} recordings",
        f"{early} of their {four['gestures']} gestures were cut 44 or 45 frames too early",
    ):
        assert sentence in text


def test_most_test_gestures_are_longer_than_the_input():
    """So 32 frames from the middle, as in the code of the authors, are not the whole gesture."""
    lengths = [g.length for g in annotations.splits(ROOT / "data" / "annotations")["test"]]
    assert round(100 * mean(length > FRAMES for length in lengths)) == 95


def test_pictures_are_described_as_they_are():
    runs = metrics.load(RESULTS / "test_predictions.csv")["clip_0"]
    chances = runs.chances[runs.clips.index("1CV12_21_R_#111_3059")]  # the hand on the banner
    shown = f"{NAMES[CODES[chances.argmax()]]} {chances.max():.2f}"
    assert shown in text_of("README.md") and shown in text_of("README.pl.md")

    performed, answers = [], []
    for item in report.load(RESULTS / "replay.json"):
        last = item["chances"][-1]
        performed.append(NAMES[item["performed"]])
        answers.append(NAMES[CODES[last.index(max(last))]])
    assert performed == ["throw left", "zoom in", "open twice", "double click, 2 fingers"]
    assert answers == ["throw left", "zoom in", "open twice", "click, 2 fingers"]


def test_the_main_number_is_the_video_network_alone():
    main = percent(METHODS["clip"]["accuracy"])
    for name, number in (("README.md", main), ("README.pl.md", polish(main))):
        lead = (ROOT / name).read_text(encoding="utf-8").split("\n# ")[1].split("<img")[0]
        assert number in lead
        assert lead.count("**") == 2  # one number stands out


def test_counts_speed_and_size():
    """Whole numbers. The Polish text has the same ones, which is checked above."""
    splits = annotations.splits(ROOT / "data" / "annotations")
    train, validation, test = (len({g.person for g in splits[name]}) for name in ("train", "validation", "test"))
    count, epochs = len(splits["test"]), len(report.load(RESULTS / "training.json")["clip_0"])
    minutes = sum(row["minutes"] for row in report.load(RESULTS / "training.json")["clip_0"])
    speed = report.load(RESULTS / "speed.json")
    times, sizes = speed["milliseconds"], {name: size / 1e6 for name, size in speed["parameters"].items()}
    four = report.load(RESULTS / "first_version.json")["numbered by picture"]["recordings"]
    kept = SUMMARY["without_unconfirmed_recordings"]
    text = text_of("README.md")
    for sentence in (
        f"names one of {len(CODES)} hand gestures. For {test} people it has never seen it is right in "
        f"{percent(METHODS['clip']['accuracy'])} of {count} cases",
        f"It learned on {train} people, seven others",
        f"{train + validation} people to learn from and the same {test} people and {count} gestures",
        f"mean of {len(METHODS['points']['runs'])} runs",
        f"has {sizes['point network']:.2f} million parameters instead of {sizes['video network']:.1f} million",
        f"finding the hand in {FRAMES} frames takes about {round(times['hand points in 32 frames, cpu'], -1):.0f} ms",
        f"The video network needs {times['video network, mps']:.0f} ms",
        f"Both networks had {epochs} epochs",
        f"it was trained for {epochs} epochs",
        f"measured on the {count} test gestures",
        f"chosen on {validation} training people",
        f"{four} recordings count differently",
        f"left out {kept['rule_before_the_test']['recordings_left_out']} of them",
        f"about {round(minutes, -1):.0f} minutes",
    ):
        assert sentence in text
    assert times["point network, cpu"] < 1
    assert validation == VALIDATION_PEOPLE == 7
