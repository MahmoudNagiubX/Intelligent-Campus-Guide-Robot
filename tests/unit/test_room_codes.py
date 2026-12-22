import pytest

from app.retrieval.room_codes import to_room_code


@pytest.mark.parametrize(
    ("spoken", "code"),
    [
        ("C one hundred twelve", "C112"),
        ("c one hundred twelve", "C112"),
        ("C one hundred fourteen ", "C114"),
        ("C two hundred five", "C205"),
        ("C one hundred and twenty one", "C121"),
        ("C112", "C112"),
        ("Main hall", "Main hall"),
        ("", None),
        (None, None),
    ],
)
def test_to_room_code(spoken: str | None, code: str | None) -> None:
    assert to_room_code(spoken) == code
