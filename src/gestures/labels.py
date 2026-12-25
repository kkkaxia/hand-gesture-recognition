"""The 13 gestures of IPN Hand, in the order used by every model and table here."""

NAMES = {
    "B0A": "point, 1 finger",
    "B0B": "point, 2 fingers",
    "G01": "click, 1 finger",
    "G02": "click, 2 fingers",
    "G03": "throw up",
    "G04": "throw down",
    "G05": "throw left",
    "G06": "throw right",
    "G07": "open twice",
    "G08": "double click, 1 finger",
    "G09": "double click, 2 fingers",
    "G10": "zoom in",
    "G11": "zoom out",
}
CODES = list(NAMES)
INDEX = {code: i for i, code in enumerate(CODES)}
NO_GESTURE = "D0X"  # stretches between gestures, not used

_SWAPPED = {INDEX["G05"]: INDEX["G06"], INDEX["G06"]: INDEX["G05"]}


def mirrored(label: int) -> int:
    """What a gesture becomes in a mirror: left and right change places, the rest stays."""
    return _SWAPPED.get(label, label)


# How a training gesture is changed at random: (one draw for the whole gesture, the label follows the mirror)
VARIANTS = {
    "clip": (True, True),  # used by the final models
    "label": (True, False),  # a mirrored "throw left" is still called "throw left"
    "frame": (False, False),  # as in the first version: every frame gets its own draw
}
