import pytest
from hypothesis import given
from hypothesis import strategies as st

from explorer.domain import InvalidRequest
from explorer.search.safety import check_query


def test_query_loses_the_spaces_around_it() -> None:
    assert check_query("  sluneční energie \n") == "sluneční energie"


@pytest.mark.parametrize("text", ["", "   ", "\t\n"])
def test_empty_query_is_refused(text: str) -> None:
    with pytest.raises(InvalidRequest, match="empty"):
        check_query(text)


def test_long_query_is_refused_without_repeating_it() -> None:
    text = "tajnýřetězec " * 10
    with pytest.raises(InvalidRequest, match="longer than 100 characters") as caught:
        check_query(text, max_characters=100)
    assert "tajnýřetězec" not in str(caught.value)


def test_query_of_the_longest_length_passes() -> None:
    assert check_query("a" * 100, max_characters=100) == "a" * 100


@given(st.text(max_size=40))
def test_every_query_is_refused_or_passes_without_its_spaces(text: str) -> None:
    try:
        checked = check_query(text, max_characters=20)
    except InvalidRequest:
        assert not text.strip() or len(text.strip()) > 20
    else:
        assert checked == text.strip()
        assert 1 <= len(checked) <= 20
