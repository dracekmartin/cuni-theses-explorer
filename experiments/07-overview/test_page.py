"""What the page shows of a record, and what it keeps hidden."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from page import load_runs, render_run


def _candidate(number: int | None, text: str, *, dropped: bool = False) -> dict[str, Any]:
    return {
        "number": number,
        "title": "A <b>title</b>",
        "year": 2020,
        "faculty": None,
        "url": "https://dspace.test/handle/1",
        "dense_score": 0.5,
        "rerank_score": 0.9,
        "text": text,
        "dropped": dropped,
    }


def _record(**changes: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "name": "20261213-150000-q",
        "query": "q <script>",
        "created": "2026-12-13T15:00:00+01:00",
        "ui_language": "cs",
        "answer_language": "cs",
        "settings": {"min_chunk_score": 0.2},
        "timings": {"total": 30.0},
        "gates": [{"gate": "safety of the chunks", "passed": True, "reason": "", "dropped": [2]}],
        "llm_calls": [],
        "stopped": None,
        "sentences": [],
        "answer": None,
        "results": [],
        "candidates": [
            _candidate(1, "kept text"),
            _candidate(2, "dropped text", dropped=True),
            _candidate(None, "unchosen text"),
        ],
    }
    return record | changes


def test_only_chunks_that_the_safety_gate_kept_show_their_text() -> None:
    page = render_run(_record())
    assert "kept text" in page
    assert "dropped text" not in page
    assert "unchosen text" not in page


def test_no_chunk_text_shows_before_the_safety_gate_ran() -> None:
    page = render_run(_record(gates=[{"gate": "evidence", "passed": False, "reason": "1"}]))
    assert "kept text" not in page


def test_a_stop_at_the_safety_gate_hides_the_sentences_and_the_chunks() -> None:
    sentence = {"text": "refused sentence", "citations": [1], "grade": "full", "reason": ""}
    stopped = {"gate": "safety", "message": "no overview"}
    page = render_run(_record(sentences=[sentence], stopped=stopped))
    assert "no overview" in page
    assert "refused sentence" not in page
    assert "kept text" not in page
    assert "0.9" not in page


def test_only_sentences_of_the_answer_show_their_text() -> None:
    kept = {"text": "kept sentence", "citations": [1], "grade": "full", "reason": ""}
    unsupported = {"text": "unchecked sentence", "citations": [], "grade": "none", "reason": ""}
    page = render_run(_record(sentences=[kept, unsupported], answer=[kept]))
    assert "kept sentence" in page
    assert "unchecked sentence" not in page
    stopped = {"gate": "support", "message": "not backed"}
    page = render_run(_record(sentences=[kept, unsupported], stopped=stopped))
    assert "kept sentence" not in page


def test_the_reason_of_a_safety_gate_and_the_thesis_of_a_dropped_chunk_stay_hidden() -> None:
    gate = {"gate": "safety of the chunks", "passed": True, "reason": "Eva", "dropped": [2]}
    candidates = [_candidate(2, "dropped text", dropped=True)]
    page = render_run(_record(gates=[gate], candidates=candidates))
    assert "Eva" not in page
    assert "1 chunks dropped" in page
    assert "title" not in page.split("<h2>2.")[1]


def test_an_unreadable_record_is_left_out_of_the_list(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "20261213-150000-q.json").write_text(json.dumps(_record()), encoding="utf-8")
    (runs / "20261213-150100-cut.json").write_text('{"name": "cut', encoding="utf-8")
    assert [record["name"] for record in load_runs(tmp_path)] == ["20261213-150000-q"]


def test_text_from_the_record_is_escaped() -> None:
    page = render_run(_record())
    assert "<script>" not in page
    assert "<b>title</b>" not in page
