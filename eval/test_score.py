"""Unit tests of the averages of score.py on a small version computed by hand."""

from __future__ import annotations

from typing import Any

import pytest
import score

QUERIES = [
    {"id": "ki-0001-title-cs", "type": "title", "lang": "cs", "target_lang": "cs", "group": "1"},
    {"id": "ki-0002-title-en", "type": "title", "lang": "en", "target_lang": "cs", "group": "2"},
    {"id": "ki-0003-none", "type": "exact", "lang": None, "target_lang": "cs", "group": "3"},
    {"id": "ki-0004-exact-cs", "type": "exact", "lang": "cs", "target_lang": "cs", "group": "4"},
    {"id": "topic-01-cs", "type": "topic", "lang": "cs", "target_lang": None, "group": "5"},
]
QRELS = {
    "ki-0001-title-cs": {"t1": 2},
    "ki-0002-title-en": {"t2": 2},
    "ki-0003-none": {"t3": 2},
    "ki-0004-exact-cs": {"t4": 2},
    "topic-01-cs": {"t5": 2},
}
# The targets at ranks 1, 2 and 1, the fourth not found: reciprocal ranks 1, 1/2, 1 and 0.
RUN = {
    "ki-0001-title-cs": ["t1"],
    "ki-0002-title-en": ["x", "t2"],
    "ki-0003-none": ["t3"],
    "ki-0004-exact-cs": ["x"],
    "topic-01-cs": ["t5"],
}


@pytest.fixture
def known_item(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setattr(score, "load_queries", lambda version: QUERIES)
    monkeypatch.setattr(score, "load_qrels", lambda version: QRELS)
    return score.score("v-test", RUN)["known_item"]


def test_an_exact_query_is_a_known_item_query(known_item: dict[str, Any]) -> None:
    assert known_item["all"]["queries"] == 4
    assert known_item["all"]["mrr@10"] == pytest.approx((1 + 0.5 + 1 + 0) / 4)
    assert known_item["by_type"]["exact"]["mrr@10"] == pytest.approx(0.5)


def test_a_query_without_a_language_is_neither_cross_lingual_nor_in_the_same_language(
    known_item: dict[str, Any],
) -> None:
    assert known_item["cross_lingual"]["queries"] == 1
    assert known_item["same_language"]["queries"] == 2
    assert known_item["same_language"]["mrr@10"] == pytest.approx(0.5)
    assert known_item["by_lang"]["none->cs"]["queries"] == 1


def test_only_the_types_of_the_version_are_split(known_item: dict[str, Any]) -> None:
    assert set(known_item["by_type"]) == {"title", "exact"}


def test_an_exact_query_is_not_a_topic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(score, "load_queries", lambda version: QUERIES)
    monkeypatch.setattr(score, "load_qrels", lambda version: QRELS)
    assert score.score("v-test", RUN)["topic"]["all"]["queries"] == 1
