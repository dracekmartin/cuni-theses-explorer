"""Temporary interfaces of the index builds that the search reads.

When `load_setup` builds a `PipelineSearcher`, the searcher asks `CurrentBuilds` for the
build that serves each of its index specs, such as `chunks-1000.bge-m3`, and a step such as
`source.dense.v1` searches the vectors of that build through `DenseIndex`.

Only the fake index in `explorer.testing` implements these interfaces. Reading index builds
from PostgreSQL belongs to `explorer.indexes`, next to the dense index builder, and the
search will use that in their place.
"""

from dataclasses import dataclass
from typing import Protocol

from explorer.models.embedding import EncoderSpec, Vector
from explorer.search.candidates import ChunkRanking


@dataclass(frozen=True, slots=True)
class IndexBuild:
    """Which build of an index spec a search reads, as the fingerprint of the setup records it."""

    build_id: str
    # The snapshot of the catalog that the build covers.
    snapshot: str


class DenseIndex(Protocol):
    """The vectors of the chunks of one build, which `source.dense.v1` searches."""

    @property
    def build(self) -> IndexBuild:
        """Return the build whose vectors `find_nearest` searches."""
        ...

    @property
    def encoder(self) -> EncoderSpec:
        """Return the encoder that embedded the chunks, which has to embed the query too."""
        ...

    def find_nearest(self, vector: Vector, count: int) -> ChunkRanking:
        """Return at most `count` chunks, scored by the cosine of their vectors with `vector`."""
        ...


class CurrentBuilds(Protocol):
    """The builds that serve the index specs now, which `PipelineSearcher` asks when it loads."""

    def find_dense_index(self, name: str) -> DenseIndex:
        """Return the dense index of the build that serves a spec, or raise `ConfigurationError`."""
        ...
