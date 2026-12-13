"""The chunks that an overview may cite: found by the search, scored by the reranker, chosen.

The overview works with the candidates of the search, so it takes the chunks of the theses
that the search returned, after the visibility guard. The search of the app ranks them by
the cosine of BGE-M3 alone, and the reranker scores them again: its score says how well
a chunk answers the query, which the first gate needs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from psycopg import Connection, sql
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool
from sentence_transformers import CrossEncoder

from explorer.catalog.cards import find_cards
from explorer.db.connection import borrow_connection
from explorer.search.candidates import ScoredThesis
from explorer.texts.chunker import schema_of_chunking

CHUNKING = "sentences_1000"
RERANKER = "BAAI/bge-reranker-v2-m3"

type Pool = ConnectionPool[Connection[TupleRow]]


@dataclass(frozen=True)
class Settings:
    """The parameters of the overview, kept in the record of every run."""

    # On the CPU of the desktop the reranker takes about 1 s per chunk (measured on
    # 2026-12-13), so the overview reranks only the best chunks of the first theses.
    rerank_depth: int = 16
    chunks_per_thesis: int = 2
    max_citations: int = 8
    # The lowest score of the reranker (after its sigmoid) for a chunk to be cited.
    min_chunk_score: float = 0.2
    # The first gate stops an overview with fewer citable chunks than this.
    min_chunks: int = 2
    # The second gate stops an answer with fewer supported sentences than this.
    min_supported: int = 2
    sentences: str = "4 to 6"


@dataclass
class Passage:
    """A chunk that the overview may cite, with the card of its thesis and its scores."""

    chunk_id: int
    thesis_id: str
    version: int
    title: str
    year: int | None
    faculty: str | None
    url: str
    dense_score: float
    text: str
    rerank_score: float | None = None
    # The number that the LLM cites, given only to the chosen chunks.
    number: int | None = None


def find_passages(
    pool: Pool, theses: Sequence[ScoredThesis], settings: Settings, dspace_url: str
) -> list[Passage]:
    """Return the best body chunks of the first theses, at most `chunks_per_thesis` of each.

    The list ends at `rerank_depth` chunks, the theses and their chunks in the order of the
    search. A chunk whose text the chunking no longer holds is left out: the chunker gives
    new ids to a version that it splits again, and the index build can still hold the old
    ones.
    """
    picked = []
    for thesis in theses:
        body = [chunk for chunk in thesis.chunks if chunk.source == "body"]
        picked.extend(body[: settings.chunks_per_thesis])
        if len(picked) >= settings.rerank_depth:
            break
    picked = picked[: settings.rerank_depth]
    with borrow_connection(pool, "cannot read chunks") as connection:
        rows = connection.execute(
            sql.SQL("SELECT id, text FROM {}.chunks WHERE id = ANY(%s)").format(
                sql.Identifier(schema_of_chunking(CHUNKING))
            ),
            ([int(chunk.chunk_id) for chunk in picked],),
        ).fetchall()
        cards = find_cards(connection, {chunk.thesis_id for chunk in picked})
    texts = {chunk_id: text for chunk_id, text in rows}
    return [
        Passage(
            chunk_id=int(chunk.chunk_id),
            thesis_id=str(chunk.thesis_id),
            version=int(chunk.version),
            title=cards[chunk.thesis_id].title,
            year=cards[chunk.thesis_id].year,
            faculty=cards[chunk.thesis_id].faculty,
            url=f"{dspace_url}/handle/{chunk.thesis_id}",
            dense_score=round(chunk.score, 4),
            text=texts[int(chunk.chunk_id)],
        )
        for chunk in picked
        if int(chunk.chunk_id) in texts
    ]


def describe_results(
    pool: Pool, theses: Sequence[ScoredThesis], dspace_url: str
) -> list[dict[str, Any]]:
    """Return the title, year, faculty and link of each thesis, for the list of results."""
    with borrow_connection(pool, "cannot read cards") as connection:
        cards = find_cards(connection, [thesis.thesis_id for thesis in theses])
    return [
        {
            "thesis_id": str(thesis.thesis_id),
            "title": cards[thesis.thesis_id].title,
            "year": cards[thesis.thesis_id].year,
            "faculty": cards[thesis.thesis_id].faculty,
            "url": f"{dspace_url}/handle/{thesis.thesis_id}",
            "score": round(thesis.score, 4),
        }
        for thesis in theses
        if thesis.thesis_id in cards
    ]


def rerank(reranker: CrossEncoder, query: str, passages: Sequence[Passage]) -> None:
    """Give each passage the score of the reranker, between 0 and 1."""
    if not passages:
        return
    scores = reranker.predict([(query, passage.text) for passage in passages], batch_size=8)
    for passage, score in zip(passages, scores, strict=True):
        passage.rerank_score = round(float(score), 4)


def choose_citations(passages: Sequence[Passage], settings: Settings) -> list[Passage]:
    """Return the chunks to cite, numbered from 1, the best by the reranker first.

    A chunk needs the score `min_chunk_score`, and at most `max_citations` are chosen.
    `find_passages` already took at most `chunks_per_thesis` chunks of each thesis.
    """
    ranked = sorted(passages, key=lambda passage: -(passage.rerank_score or 0))
    chosen = [
        passage for passage in ranked if (passage.rerank_score or 0) >= settings.min_chunk_score
    ][: settings.max_citations]
    for number, passage in enumerate(chosen, start=1):
        passage.number = number
    return chosen


def format_passages(passages: Sequence[Passage]) -> str:
    """Return the chunks numbered for a prompt, each under the title and year of its thesis."""
    return "\n\n".join(
        f"[{passage.number}] {passage.title} ({passage.year or 'year unknown'})\n{passage.text}"
        for passage in passages
    )
