"""The records of the new targets of v3 and their kept LLM answers, on a text written by hand."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from generate_queries import about_prompt
from generate_v3_queries import prepare, set_aside_stale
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
