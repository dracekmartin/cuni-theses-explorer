"""The records of the new targets of v3, their kept LLM answers, the queries kept from v2 and
the written files of a part, on data written by hand."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import generate_v3_queries
import pytest
from build_v3_targets import Target
from generate_queries import about_prompt
from generate_v3_queries import carry_over, prepare, set_aside_stale, write_part
from test_abstracts import CZECH, ENGLISH, thesis_text


def entry() -> dict[str, Any]:
    return {
        "handle": "fake-1",
        "faculty": "Fakulta A",
        "title": "Pohyb dětí",
        "title_lang": "cs",
        "language": "cs",
        "abstract_cs": CZECH[: CZECH.index(" porovnává")] + "...",
        "abstract_en": None,
        "body": {"url": "https://example.org/fake-1.txt", "size": 30_000},
    }


def test_new_target_gets_its_abstracts_completed_from_the_text() -> None:
    thesis = prepare(entry(), thesis_text())

    assert (thesis.abstract_cs, thesis.abstract_en) == (CZECH, ENGLISH)
    assert thesis.abstract_source == {"cs": "metadata+text", "en": "text"}
    assert (thesis.source, thesis.text_link) == ("v3", "https://example.org/fake-1.txt")


def keep(folder: Path, name: str, record: dict[str, Any]) -> Path:
    path = folder / name
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def test_answers_that_no_longer_fit_the_target_are_set_aside(tmp_path: Path) -> None:
    text = thesis_text()
    thesis = prepare(entry(), text)
    passage = "V teoretické části shrnuje dosavadní poznatky o pohybu a jeho vzta-"
    about = keep(tmp_path, "fake-1.about.json", {"prompt": "an older prompt"})
    detail = keep(tmp_path, "fake-1.detail.json", {"passage": passage})

    moved = set_aside_stale(thesis, text, tmp_path)

    assert [path.name.split(".stale-")[0] for path in moved] == ["fake-1.about"]
    assert not about.exists() and moved[0].exists() and detail.exists()

    keep(tmp_path, "fake-1.about.json", {"prompt": about_prompt(thesis)})
    keep(tmp_path, "fake-1.detail.json", {"passage": "a passage of another text"})

    moved = set_aside_stale(thesis, text, tmp_path)

    assert [path.name.split(".stale-")[0] for path in moved] == ["fake-1.detail"]
    assert (tmp_path / "fake-1.about.json").exists()


def v2_queries(number: int, handle: str) -> list[dict[str, Any]]:
    return [
        {"id": f"ki-{number:04d}-{kind}-cs", "type": kind, "target": handle, "target_lang": "cs"}
        for kind in ("title", "detail", "exact")
    ]


def test_exact_query_of_v2_stays_only_when_no_other_thesis_holds_its_term() -> None:
    target = Target("dev", 7, "fake-7", "fake-7")

    alone, _ = carry_over(target, v2_queries(7, "fake-7"), {"fake-7"}, False, "cs")
    shared, reasons = carry_over(target, v2_queries(7, "fake-7"), {"fake-7", "fake-8"}, False, "cs")
    lost, _ = carry_over(target, v2_queries(7, "fake-7"), {"fake-8"}, False, "cs")

    assert [item["type"] for item in alone] == ["title", "detail", "exact"]
    assert [item["type"] for item in shared] == ["title", "detail"]
    assert reasons == ["ki-0007-exact-cs: the term is in 1 other theses of the corpus"]
    assert [item["type"] for item in lost] == ["title", "detail"]


def test_replaced_target_keeps_detail_only_when_the_representative_holds_the_passage() -> None:
    target = Target("test", 9, "fake-rigorous", "fake-master")
    queries = v2_queries(9, "fake-master")

    held, _ = carry_over(target, queries, {"fake-rigorous"}, True, "en")
    missing, reasons = carry_over(target, queries, {"fake-rigorous"}, False, "en")

    assert [item["type"] for item in held] == ["title", "detail", "exact"]
    assert {(item["target"], item["target_lang"]) for item in held} == {("fake-rigorous", "en")}
    assert [item["type"] for item in missing] == ["title", "exact"]
    assert reasons == ["ki-0009-detail-cs: the passage is not in the text of the representative"]


def test_written_part_keeps_its_topics_with_their_judgments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(generate_v3_queries, "EVAL_DIR", tmp_path)
    folder = tmp_path / "dev"
    folder.mkdir()
    topic = {"id": "t-01-cs", "type": "topic", "target": None}
    old = {"id": "ki-0001-title-cs", "type": "title", "target": "fake-old"}
    rows = [old, topic]
    (folder / "queries.jsonl").write_text("".join(f"{json.dumps(row)}\n" for row in rows))
    (folder / "qrels.txt").write_text(
        "ki-0001-title-cs 0 fake-old 2\nt-01-cs 0 fake-3 2\nt-01-cs 0 fake-4 0\n"
    )
    new = {"id": "ki-0001-title-cs", "type": "title", "target": "fake-new"}

    write_part("dev", [new])

    queries = [json.loads(line) for line in (folder / "queries.jsonl").read_text().splitlines()]
    assert queries == [new, topic]
    assert (folder / "qrels.txt").read_text().splitlines() == [
        "t-01-cs 0 fake-3 2",
        "t-01-cs 0 fake-4 0",
        "ki-0001-title-cs 0 fake-new 2",
    ]
