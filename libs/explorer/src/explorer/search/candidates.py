"""Rankings that the steps of a search pass to each other.

A step of a search, such as `source.dense.v1`, returns a `ChunkRanking` or a
`ThesisRanking`, and the next step reads it.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from explorer.domain import ChunkId, ThesisId, Version

type ChunkSource = Literal["body", "metadata"]
"""Where a chunk comes from: `body` from the text, `metadata` from title, keywords and abstract."""


class Unit(StrEnum):
    """Whether a ranking holds chunks or theses, which `PipelineSearcher` checks between steps."""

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
    """A version of a thesis with its score and the chunks that matched the query, best first."""

    thesis_id: ThesisId
    version: Version
    score: float
    chunks: tuple[ScoredChunk, ...] = ()


@dataclass(frozen=True, slots=True)
class ChunkRanking:
    """Chunks from the highest score down, a tie broken by the lower id of the chunk."""

    candidates: tuple[ScoredChunk, ...]

    def __post_init__(self) -> None:
        """Sort the chunks into the order of the ranking and refuse a chunk that comes twice."""
        # Ties go by the id, so the order of equal scores does not depend on chance.
        ordered = tuple(sorted(self.candidates, key=lambda c: (-c.score, c.chunk_id)))
        if len({c.chunk_id for c in ordered}) < len(ordered):
            raise ValueError("a chunk comes twice in a ranking")
        object.__setattr__(self, "candidates", ordered)

    @classmethod
    def from_chunks(cls, chunks: Iterable[ScoredChunk]) -> "ChunkRanking":
        """Return the ranking of chunks given in any order."""
        return cls(tuple(chunks))

    def keep_best(self, count: int) -> "ChunkRanking":
        """Return a ranking of only the `count` best chunks."""
        return ChunkRanking(self.candidates[:count])


@dataclass(frozen=True, slots=True)
class ThesisRanking:
    """Theses from the highest score down, a tie broken by the lower id of the thesis."""

    candidates: tuple[ScoredThesis, ...]

    def __post_init__(self) -> None:
        """Sort the theses into the order of the ranking and refuse a thesis that comes twice."""
        ordered = tuple(sorted(self.candidates, key=lambda t: (-t.score, t.thesis_id)))
        if len({t.thesis_id for t in ordered}) < len(ordered):
            raise ValueError("a thesis comes twice in a ranking")
        object.__setattr__(self, "candidates", ordered)

    @classmethod
    def from_theses(cls, theses: Iterable[ScoredThesis]) -> "ThesisRanking":
        """Return the ranking of theses given in any order."""
        return cls(tuple(theses))

    def keep_best(self, count: int) -> "ThesisRanking":
        """Return a ranking of only the `count` best theses."""
        return ThesisRanking(self.candidates[:count])


type Ranking = ChunkRanking | ThesisRanking
