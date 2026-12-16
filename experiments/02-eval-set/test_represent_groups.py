"""A run written again with the members of groups as their representatives, on handles
written by hand."""

from __future__ import annotations

from pathlib import Path

from represent_groups import read_run, represent, write_run

STANDS_FOR = {"fake-2": "fake-1", "fake-1": "fake-1", "fake-9": "fake-8"}
CORPUS = {"fake-1", "fake-3"}


def test_a_member_takes_the_rank_and_score_where_its_group_first_appears() -> None:
    ranking = [("fake-2", "0.9"), ("fake-3", "0.8"), ("fake-1", "0.7")]
    assert represent(ranking, STANDS_FOR, CORPUS) == [("fake-1", "0.9"), ("fake-3", "0.8")]


def test_a_thesis_outside_the_corpus_is_left_out_even_as_a_representative() -> None:
    ranking = [("fake-9", "0.9"), ("fake-4", "0.8"), ("fake-3", "0.7")]
    assert represent(ranking, STANDS_FOR, CORPUS) == [("fake-3", "0.7")]


def test_a_written_run_reads_back_with_ranks_from_1(tmp_path: Path) -> None:
    path = tmp_path / "runs" / "setup.run"
    write_run(path, {"q-1": [("fake-1", "0.9"), ("fake-3", "0.8")]}, "setup")
    assert path.read_text(encoding="utf-8").splitlines() == [
        "q-1 Q0 fake-1 1 0.9 setup",
        "q-1 Q0 fake-3 2 0.8 setup",
    ]
    assert read_run(path) == {"q-1": [("fake-1", "0.9"), ("fake-3", "0.8")]}


def test_a_run_is_read_in_the_order_of_its_rank_column(tmp_path: Path) -> None:
    path = tmp_path / "setup.run"
    path.write_text("q-1 Q0 fake-3 2 0.8 s\nq-1 Q0 fake-1 1 0.9 s\n", encoding="utf-8")
    assert read_run(path) == {"q-1": [("fake-1", "0.9"), ("fake-3", "0.8")]}
