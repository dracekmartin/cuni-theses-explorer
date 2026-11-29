"""Temporary interfaces of the index builds that the search reads.

Only the fake index in explorer.testing implements them. Reading index builds from
PostgreSQL belongs to explorer.indexes, next to the dense index builder, and the search will
use that in place of these interfaces.
"""

from dataclasses import dataclass
from typing import Protocol

from explorer.models.embedding import EncoderSpec, Vector
from explorer.search.candidates import ChunkRanking


@dataclass(frozen=True, slots=True)
class IndexBuild:
    """One finished build of an index spec, as its manifest describes it."""

    build_id: str
    # The state of the catalog that the build covers.
    snapshot: str


class DenseIndex(Protocol):
    """Vectors of the chunks of one index build."""

    @property
    def build(self) -> IndexBuild:
        """Return the build that answers."""
        ...

    @property
    def encoder(self) -> EncoderSpec:
        """Return the encoder of the chunks, which has to encode the query too."""
        ...

    def nearest(self, vector: Vector, count: int) -> ChunkRanking:
        """Return at most `count` chunks nearest to the vector, scored by cosine similarity."""
        ...


class CurrentBuilds(Protocol):
    """The builds that serve the index specs now, by the name of the spec."""

    def dense(self, name: str) -> DenseIndex:
        """Return the dense index of the build that serves a spec, or raise ConfigurationError."""
        ...
