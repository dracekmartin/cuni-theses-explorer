"""The visibility guard, which removes from every result what DSpace does not publish now.

An index build can be older than the catalog, so a result can hold a thesis that DSpace has
withdrawn, locked or corrected since the build. The guard compares every result with the
current access status in the catalog, and no setup can turn it off.
"""

from collections.abc import Callable, Collection, Mapping
from dataclasses import replace

from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from explorer.catalog.access import current_access
from explorer.db.connection import borrow_connection
from explorer.domain import AccessStatus, ThesisAccess, ThesisId
from explorer.search.candidates import ScoredChunk, ScoredThesis, ThesisRanking

type AccessLookup = Callable[[Collection[ThesisId]], Mapping[ThesisId, ThesisAccess]]
"""Returns the current version and access status of each thesis id it gets.

A thesis that the catalog does not know is missing from the result.
"""


def build_access_lookup(pool: ConnectionPool[Connection[TupleRow]]) -> AccessLookup:
    """Return an `AccessLookup` that reads the catalog with a connection of `pool` per call.

    Each call borrows a connection, so threads of the API can search at once. The lookup
    raises what `borrow_connection` raises, such as `Unavailable` for a lost connection or
    a pool without a free connection in time.
    """

    def look_up(thesis_ids: Collection[ThesisId]) -> Mapping[ThesisId, ThesisAccess]:
        with borrow_connection(pool, "cannot read the access of theses") as connection:
            return current_access(connection, thesis_ids)

    return look_up


def hide_unpublished(
    ranking: ThesisRanking, access: Mapping[ThesisId, ThesisAccess]
) -> ThesisRanking:
    """Return `ranking` without the theses and chunks that DSpace does not publish now.

    The guard drops a thesis that the catalog does not know, has withdrawn or knows in
    another version, a chunk of another version and a body chunk of a locked text. A thesis
    that came with chunks and lost all of them goes too, and a thesis that keeps some of
    them keeps its score. A thesis that a step found without chunks stays when it passes the
    checks of the thesis. For example, when DSpace locks the text of thesis `a`, `a` with
    a body chunk and a metadata chunk keeps only the metadata chunk, and `a` with only body
    chunks is dropped.
    """
    kept: list[ScoredThesis] = []
    for thesis in ranking.candidates:
        current = access.get(thesis.thesis_id)
        if (
            current is None
            or current.status is AccessStatus.WITHDRAWN
            or current.version != thesis.version
        ):
            continue
        chunks = tuple(chunk for chunk in thesis.chunks if _is_shown(chunk, current))
        if thesis.chunks and not chunks:
            continue
        kept.append(replace(thesis, chunks=chunks))
    return ThesisRanking(tuple(kept))


def _is_shown(chunk: ScoredChunk, current: ThesisAccess) -> bool:
    locked = current.status is AccessStatus.TEXT_LOCKED and chunk.source == "body"
    return chunk.version == current.version and not locked
