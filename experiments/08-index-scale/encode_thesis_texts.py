"""Embed the title and abstract of each thesis of index build 1, the second vector of a thesis.

A thesis gets one text per language of its abstracts: the title in that language, or its
main title where it has none, then the abstract. A thesis without an abstract gets its main
title alone. Texts in one language keep the title and the abstract that a reader of that
language sees, and the keywords are left out. The metadata come from the catalog of the
development database as DSpace gives them, with HTML entities decoded.

The vectors go to `thesis_texts.npz` in the data folder, for `measure.py theses-text`.

Usage, from the root of the repository:
    EXPLORER_DATABASE_PASSWORD=... uv run python experiments/08-index-scale/encode_thesis_texts.py
"""

from __future__ import annotations

import html
import time
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from common import CORPORA, connect_dev, find_data_folder
from numpy.typing import NDArray

from explorer_models_local.bge_m3 import BgeM3Params, build

BATCH = 256
FIELDS = ("dc.title", "dc.title.translated", "dc.description.abstract")


@dataclass
class Metadata:
    main_title: str = ""
    titles: dict[str, str] = field(default_factory=dict[str, str])
    translations: dict[str, str] = field(default_factory=dict[str, str])
    abstracts: dict[str, str] = field(default_factory=dict[str, str])


def read_metadata() -> dict[str, Metadata]:
    """Return the titles and abstracts of the theses of index build 1, by thesis id."""
    theses: defaultdict[str, Metadata] = defaultdict(Metadata)
    with connect_dev() as dev:
        rows = dev.execute(
            "SELECT v.thesis_id, item->>0, item->>1, coalesce(item->>2, '')"
            " FROM (SELECT DISTINCT thesis_id, version FROM index_1.entries) AS used"
            " JOIN catalog.versions AS v USING (thesis_id, version),"
            " jsonb_array_elements(v.metadata) WITH ORDINALITY AS fields(item, position)"
            " WHERE item->>0 = ANY(%s) ORDER BY v.thesis_id, position",
            (list(FIELDS),),
        ).fetchall()
    for thesis_id, name, value, language in rows:
        thesis = theses[thesis_id]
        text = clean(value)
        if name == "dc.description.abstract":
            thesis.abstracts.setdefault(language, text)
            continue
        if name == "dc.title":
            thesis.main_title = thesis.main_title or text
            thesis.titles.setdefault(language, text)
        else:
            thesis.translations.setdefault(language, text)
    return dict(theses)


def clean(value: str) -> str:
    """Return `value` on one line, with HTML entities decoded even where DSpace encoded twice."""
    while (plain := html.unescape(value)) != value:
        value = plain
    return " ".join(value.split())


def build_texts(theses: dict[str, Metadata]) -> list[tuple[str, str, str]]:
    """Return a thesis id, a language and a text for each text to embed."""
    texts: list[tuple[str, str, str]] = []
    for thesis_id, thesis in sorted(theses.items()):
        if not thesis.abstracts:
            texts.append((thesis_id, "", thesis.main_title))
        for language, abstract in sorted(thesis.abstracts.items()):
            # The title of the record has precedence over a translation into the same language.
            title = thesis.titles.get(language) or thesis.translations.get(language)
            texts.append((thesis_id, language, f"{title or thesis.main_title}\n{abstract}"))
    return texts


def main() -> None:
    texts = build_texts(read_metadata())
    encoder = build(BgeM3Params(device="cpu"))
    vectors: list[NDArray[np.float32]] = []
    started = time.monotonic()
    for start in range(0, len(texts), BATCH):
        batch = [text for _, _, text in texts[start : start + BATCH]]
        vectors.append(encoder.embed_chunks(batch))
        done = start + len(batch)
        print(f"{done} of {len(texts)} texts, {time.monotonic() - started:.0f} s")
    np.savez(
        find_data_folder(CORPORA["v1"]) / "thesis_texts.npz",
        thesis_ids=np.array([thesis_id for thesis_id, _, _ in texts]),
        languages=np.array([language for _, language, _ in texts]),
        vectors=np.concatenate(vectors).astype(np.float16),
        seconds=time.monotonic() - started,
    )


if __name__ == "__main__":
    main()
