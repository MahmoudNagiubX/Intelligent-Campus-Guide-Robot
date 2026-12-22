"""Convert spoken room names from the staff CSV into room codes.

`staff_en.csv` stores offices the way the robot should say them, for example
"C one hundred twelve", while every other table uses codes such as "C112".
"""

from __future__ import annotations

import re

_UNITS = {
    word: value
    for value, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen".split()
    )
}
_TENS = {
    word: value
    for value, word in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), start=2)
}


def to_room_code(room: str | None) -> str | None:
    """Return "C112" for "C one hundred twelve"; other values are only trimmed."""
    if not room or not room.strip():
        return None
    text = room.strip()
    building, *words = re.split(r"[\s-]+", text.lower())
    if len(building) != 1 or not building.isalpha() or not words:
        return text

    number = 0
    for word in words:
        if word == "and":
            continue
        if word == "hundred" and number:
            number *= 100
        elif word in _UNITS:
            number += _UNITS[word]
        elif word in _TENS:
            number += _TENS[word] * 10
        else:
            return text
    return f"{building.upper()}{number}"
