import pytest

from explorer.domain import shorten_language


@pytest.mark.parametrize(
    ("code", "expected"),
    [("cs_CZ", "cs"), ("en-US", "en"), ("sk", "sk"), ("", None), (None, None)],
)
def test_language_code_of_dspace_is_shortened_to_two_letters(
    code: str | None, expected: str | None
) -> None:
    assert shorten_language(code) == expected
