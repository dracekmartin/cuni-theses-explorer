"""Ranked lists of chunks and theses that the steps of a search pass to each other."""

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from explorer.domain import ChunkId, ThesisId, Version

type ChunkSource = Literal["body", "metadata"]
"""Where a chunk comes from: the text of the thesis, or its title, keywords and abstract."""


class Unit(StrEnum):
    """What a ranking ranks."""

    CHUNKS = "chunks"
    THESES = "theses"


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    """A chunk of one version of a thesis with its score."""

    chunk_id: ChunkId
    thesis_id: ThesisId
    version: Version
    source: ChunkSource
    score: float


@dataclass(frozen=True, slots=True)
class ScoredThesis:
    """A version of a thesis with its score and the chunks behind it, the best first."""

    thesis_id: ThesisId
    version: Version
    score: float
    chunks: tuple[ScoredChunk, ...] = ()


@dataclass(frozen=True, slots=True)
class ChunkRanking:
    """Chunks from the highest score, a tie broken by the id of the chunk."""

    candidates: tuple[ScoredChunk, ...]

    def __post_init__(self) -> None:
        """Put the chunks in the order of the ranking and refuse a chunk that comes twice."""
        # Ties go by the id, so the order of equal scores does not depend on chance.
        ordered = tuple(sorted(self.candidates, key=lambda c: (-c.score, c.chunk_id)))
        if len({c.chunk_id for c in ordered}) < len(ordered):
            raise ValueError("a chunk comes twice in a ranking")
        object.__setattr__(self, "candidates", ordered)

    @classmethod
    def of(cls, chunks: Iterable[ScoredChunk]) -> "ChunkRanking":
        """Return the ranking of the chunks."""
        return cls(tuple(chunks))

    def top(self, count: int) -> "ChunkRanking":
        """Return the first chunks of the ranking."""
        return ChunkRanking(self.candidates[:count])


@dataclass(frozen=True, slots=True)
class ThesisRanking:
    """Theses from the highest score, a tie broken by the id of the thesis."""

    candidates: tuple[ScoredThesis, ...]

    def __post_init__(self) -> None:
        """Put the theses in the order of the ranking and refuse a thesis that comes twice."""
        ordered = tuple(sorted(self.candidates, key=lambda t: (-t.score, t.thesis_id)))
        if len({t.thesis_id for t in ordered}) < len(ordered):
            raise ValueError("a thesis comes twice in a ranking")
        object.__setattr__(self, "candidates", ordered)

    @classmethod
    def of(cls, theses: Iterable[ScoredThesis]) -> "ThesisRanking":
        """Return the ranking of the theses."""
        return cls(tuple(theses))

    def top(self, count: int) -> "ThesisRanking":
        """Return the first theses of the ranking."""
        return ThesisRanking(self.candidates[:count])


type Ranking = ChunkRanking | ThesisRanking
