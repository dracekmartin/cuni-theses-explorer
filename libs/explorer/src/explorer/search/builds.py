"""Temporary interfaces through which the search reads index builds.

An index spec, such as `chunks-1000.bge-m3`, can have several builds, and one of them is
the current one. A searcher looks up the current build of each of its specs once, when its
setup loads, and keeps that build until the setup loads again.

Only the fake index in `explorer.testing` implements these interfaces. The search will
read real builds from PostgreSQL through `explorer.indexes` instead.
"""

from dataclasses import dataclass
from typing import Protocol

from explorer.models.embedding import EncoderSpec, Vector
from explorer.search.candidates import ChunkRanking


@dataclass(frozen=True, slots=True)
class IndexBuild:
    """The id of an index build and its snapshot, which the fingerprint of a setup records."""

    build_id: str
    # The snapshot of the catalog that the build was made from.
    snapshot: str


class DenseIndex(Protocol):
    """The vectors of the chunks in one index build, which `source.dense.v1` searches."""

    @property
    def index_build(self) -> IndexBuild:
        """Return the build that holds these vectors."""
        ...

    @property
    def encoder(self) -> EncoderSpec:
        """Return the encoder that embedded the chunks, which has to embed the query too."""
        ...

    def find_nearest(self, vector: Vector, count: int) -> ChunkRanking:
        """Return at most `count` chunks, scored by the cosine of their vectors with `vector`."""
        ...


class CurrentBuilds(Protocol):
    """The current build of each index spec, which a searcher looks up when its setup loads."""

    def find_dense_index(self, name: str) -> DenseIndex:
        """Return the `DenseIndex` over the current build of the spec `name`.

        Raises:
            ConfigurationError: The spec is unknown or has no finished build.
        """
        ...
