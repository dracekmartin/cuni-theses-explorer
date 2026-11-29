"""The visibility guard: what DSpace does not publish now, the search does not return."""

from collections.abc import Callable, Collection, Mapping
from dataclasses import replace

from explorer.domain import AccessStatus, ThesisAccess, ThesisId
from explorer.search.candidates import ScoredChunk, ScoredThesis, ThesisRanking

type AccessLookup = Callable[[Collection[ThesisId]], Mapping[ThesisId, ThesisAccess]]
"""The current version and access status of theses, missing for a thesis the catalog lacks."""


def visible(ranking: ThesisRanking, access: Mapping[ThesisId, ThesisAccess]) -> ThesisRanking:
    """Return the theses and chunks that DSpace publishes now, in the order of the ranking.

    An index can be older than the catalog. The guard drops a thesis that the catalog does not
    know, has withdrawn or knows in another version, chunks of other versions and body chunks
    of a locked text. A thesis that the search found only through dropped chunks goes too.
    A thesis that keeps some of its chunks keeps its score.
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
        chunks = tuple(chunk for chunk in thesis.chunks if _shown(chunk, current))
        if thesis.chunks and not chunks:
            continue
        kept.append(replace(thesis, chunks=chunks))
    return ThesisRanking(tuple(kept))


def _shown(chunk: ScoredChunk, current: ThesisAccess) -> bool:
    locked = current.status is AccessStatus.TEXT_LOCKED and chunk.source == "body"
    return chunk.version == current.version and not locked
