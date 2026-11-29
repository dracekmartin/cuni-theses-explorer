"""Rankings of chunks and theses, which the steps of a search return and read.

A ranking sorts its candidates when it is created, the highest score first and equal
scores by the lower id. The order of equal scores therefore does not depend on the order in
which a step found them, and a stored run can be compared with a new one id by id. A ranking
refuses a chunk or a thesis that comes twice with `ValueError`.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from explorer.domain import ChunkId, ThesisId, Version

type ChunkSource = Literal["body", "metadata"]
"""Where a chunk comes from: `body` from the text, `metadata` from title, keywords and abstract."""


class RankedUnit(StrEnum):
    """What a ranking holds, chunks or theses.

    When a setup loads, `PipelineSearcher` checks that every step gets the unit it reads, so
    `aggregate.best.v1` never gets theses.
    """

    CHUNKS = "chunks"
    THESES = "theses"


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    """A chunk of one version of a thesis with the score that a step gave it."""

    chunk_id: ChunkId
    thesis_id: ThesisId
    version: Version
    source: ChunkSource
    score: float


@dataclass(frozen=True, slots=True)
class ScoredThesis:
    """A version of a thesis with its score and the chunks a step found it by, best first.

    The chunks are empty when a step found the thesis without them.
    """

    thesis_id: ThesisId
    version: Version
    score: float
    chunks: tuple[ScoredChunk, ...] = ()


@dataclass(frozen=True, slots=True)
class ChunkRanking:
    """Chunks that a step found for one query, the best first."""

    candidates: tuple[ScoredChunk, ...]

    def __post_init__(self) -> None:
        ordered = tuple(sorted(self.candidates, key=lambda c: (-c.score, c.chunk_id)))
        if len({c.chunk_id for c in ordered}) < len(ordered):
            raise ValueError("a chunk comes twice in a ranking")
        object.__setattr__(self, "candidates", ordered)

    @classmethod
    def from_chunks(cls, chunks: Iterable[ScoredChunk]) -> "ChunkRanking":
        """Return the ranking of `chunks`, which may come in any order."""
        return cls(tuple(chunks))

    def keep_best(self, count: int) -> "ChunkRanking":
        """Return a ranking of only the `count` best chunks."""
        return ChunkRanking(self.candidates[:count])


@dataclass(frozen=True, slots=True)
class ThesisRanking:
    """Theses that a step or a whole search found for one query, the best first."""

    candidates: tuple[ScoredThesis, ...]

    def __post_init__(self) -> None:
        ordered = tuple(sorted(self.candidates, key=lambda t: (-t.score, t.thesis_id)))
        if len({t.thesis_id for t in ordered}) < len(ordered):
            raise ValueError("a thesis comes twice in a ranking")
        object.__setattr__(self, "candidates", ordered)

    @classmethod
    def from_theses(cls, theses: Iterable[ScoredThesis]) -> "ThesisRanking":
        """Return the ranking of `theses`, which may come in any order."""
        return cls(tuple(theses))

    def keep_best(self, count: int) -> "ThesisRanking":
        """Return a ranking of only the `count` best theses."""
        return ThesisRanking(self.candidates[:count])


type Ranking = ChunkRanking | ThesisRanking
