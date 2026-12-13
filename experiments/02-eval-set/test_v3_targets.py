"""The draw of the new targets of v3 and the fields read from the catalog of the database."""

from __future__ import annotations

import random
from collections import Counter

from build_v3_targets import Candidate, decade, draw_systematic
from catalog_v3 import read_fields, thesis_fields


def candidates(language: str, count: int, faculty: str = "Fakulta A") -> list[Candidate]:
    return [
        Candidate(
            f"fake-{language}-{faculty}-{index}", language, faculty, "diplomová práce", "2010s"
        )
        for index in range(count)
    ]


def test_draw_gives_each_language_its_share_of_the_candidates() -> None:
    pool = candidates("cs", 900) + candidates("en", 90) + candidates("sk", 10)

    drawn = draw_systematic(pool, 100, random.Random(1))

    assert Counter(item.language for item in drawn) == {"cs": 90, "en": 9, "sk": 1}


def test_draw_takes_no_candidate_twice_and_keeps_the_share_of_a_later_key() -> None:
    pool = candidates("cs", 500, "Fakulta A") + candidates("cs", 333, "Fakulta B")

    drawn = draw_systematic(pool, 200, random.Random(7))

    assert len({item.handle for item in drawn}) == 200
    # 500 of 833 candidates are 120.05 of 200 targets.
    assert Counter(item.faculty for item in drawn)["Fakulta A"] in (120, 121)


def test_decade_reads_a_year_or_a_date() -> None:
    assert [decade("2015"), decade("2009-06-20"), decade(None), decade("n.d.")] == [
        "2010s",
        "2000s",
        "",
        "",
    ]


def test_fields_of_the_catalog_map_as_in_experiment_04() -> None:
    metadata: list[list[str | None]] = [
        ["dc.title", "Vliv hluku na spánek", "cs_CZ"],
        ["dc.title.translated", "The effect of noise on sleep", "en_US"],
        ["dc.description.abstract", "Starší abstrakt", "cs_CZ"],
        ["uk.abstract.cs", "Práce měří hluk.", "cs_CZ"],
        ["dc.subject", "hluk|spánek", "cs_CZ"],
        ["dc.language.iso", "cs_CZ", None],
        ["uk.faculty-name.cs", "Fakulta A", "cs_CZ"],
    ]

    fields = thesis_fields(read_fields(metadata))

    assert fields["title_translated"] == "The effect of noise on sleep"
    assert fields["title_translated_lang"] == "en"
    assert fields["abstract_cs"] == "Práce měří hluk."
    assert fields["abstract_en"] is None
    assert fields["keywords_cs"] == ["hluk", "spánek"]
    assert (fields["language"], fields["faculty"]) == ("cs", "Fakulta A")
