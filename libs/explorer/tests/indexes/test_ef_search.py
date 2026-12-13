import pytest
from hypothesis import given
from hypothesis import strategies as st

from explorer.indexes.dense import choose_ef_search


@pytest.mark.parametrize(
    ("count", "ef_search", "length"),
    [(10, None, 40), (200, None, 200), (5000, None, 1000), (200, 20, 20), (10, 1000, 1000)],
)
def test_given_list_length_wins_and_the_default_follows_the_request(
    count: int, ef_search: int | None, length: int
) -> None:
    assert choose_ef_search(count, ef_search) == length


@given(st.integers(min_value=1, max_value=100_000))
def test_default_list_covers_the_request_within_the_limits_of_pgvector(count: int) -> None:
    length = choose_ef_search(count, None)
    assert 40 <= length <= 1000
    assert length >= min(count, 1000)
