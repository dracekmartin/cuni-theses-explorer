"""Unit tests of the comparison of two runs on small cases computed by hand."""

from __future__ import annotations

import math
from typing import Any

import pytest
from compare_runs import compare

KNOWN = 12
TOPICS = 8


def known_item(number: int) -> dict[str, Any]:
    return {"id": f"ki-{number:04d}-title-cs", "type": "title", "lang": "cs", "target_lang": "cs"}


def topic(number: int) -> dict[str, Any]:
    return {"id": f"topic-{number:02d}-cs", "type": "topic", "lang": "cs"}


QUERIES = [known_item(n) for n in range(1, KNOWN + 1)] + [topic(n) for n in range(1, TOPICS + 2)]
# The last topic has no judgments yet.
QRELS = {
    **{f"ki-{n:04d}-title-cs": {f"target-{n}": 2} for n in range(1, KNOWN + 1)},
    **{f"topic-{n:02d}-cs": {f"relevant-{n}": 2, f"other-{n}": 0} for n in range(1, TOPICS + 1)},
}


def best_first() -> dict[str, list[str]]:
    known = {f"ki-{n:04d}-title-cs": [f"target-{n}", "other"] for n in range(1, KNOWN + 1)}
    topics = {f"topic-{n:02d}-cs": [f"relevant-{n}", f"other-{n}"] for n in range(1, TOPICS + 1)}
    return known | topics


def best_second() -> dict[str, list[str]]:
    return {query_id: list(reversed(ranking)) for query_id, ranking in best_first().items()}


def test_identical_runs_do_not_differ() -> None:
    result = compare(QUERIES, QRELS, best_first(), best_first())
    assert result["mrr@10"] == {"differences": [0.0] * KNOWN}
    # The topic without judgments is not scored.
    assert result["ndcg@10"] == {"differences": [0.0] * TOPICS}
    assert result["rbo"] == {"mean": 1.0, "queries": KNOWN + TOPICS}


def test_differences_are_the_run_minus_the_baseline() -> None:
    result = compare(QUERIES, QRELS, best_second(), best_first())
    # The target moves from rank 2 to rank 1: 1 - 1/2.
    assert result["mrr@10"]["differences"] == [0.5] * KNOWN
    # The relevant thesis of grade 2 moves from rank 2 to rank 1, so nDCG@10 goes from
    # 2 / log2(3) / 2 to 1.
    assert result["ndcg@10"]["differences"] == pytest.approx([1 - 1 / math.log2(3)] * TOPICS)
    # The same two theses in the other order. At depth 2 both are shared, so the overlap is
    # 1 * 0.9^2, plus (1 - 0.9) / 0.9 times the sum 0 / 1 * 0.9 + 2 / 2 * 0.9^2.
    assert result["rbo"]["mean"] == pytest.approx(0.81 + 0.1 / 0.9 * 0.81)


def test_query_missing_from_the_run_counts_as_0() -> None:
    run = best_first()
    del run["ki-0003-title-cs"]
    differences = compare(QUERIES, QRELS, best_first(), run)["mrr@10"]["differences"]
    assert differences[2] == -1.0
    assert differences.count(0.0) == KNOWN - 1


def test_query_without_results_in_one_run_is_left_out_of_rbo() -> None:
    run = best_first()
    del run["ki-0002-title-cs"]
    result = compare(QUERIES, QRELS, best_first(), run)
    assert result["rbo"] == {"mean": 1.0, "queries": KNOWN + TOPICS - 1}


def test_query_type_that_score_py_does_not_count_is_refused() -> None:
    unknown = {"id": "ki-0013-guess-cs", "type": "guess", "lang": "cs", "target_lang": "cs"}
    with pytest.raises(ValueError, match="guess"):
        compare([*QUERIES, unknown], QRELS, best_first(), best_first())


def test_exact_query_counts_as_a_known_item_query() -> None:
    exact = {"id": "ki-0013-none", "type": "exact", "lang": None, "target_lang": "cs"}
    qrels = {**QRELS, "ki-0013-none": {"target-13": 2}}
    run = {**best_first(), "ki-0013-none": ["target-13"]}
    result = compare([*QUERIES, exact], qrels, best_second(), run)
    assert result["mrr@10"]["differences"] == [0.5] * KNOWN + [1.0]


def test_run_without_a_query_of_the_version_is_refused() -> None:
    other_version = {"q-from-elsewhere": ["target-1"]}
    with pytest.raises(ValueError, match="the run holds no query"):
        compare(QUERIES, QRELS, best_first(), other_version)
