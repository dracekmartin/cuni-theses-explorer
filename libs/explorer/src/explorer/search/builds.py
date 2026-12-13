"""The interfaces through which the search reads index builds.

An index spec, such as `chunks-1000.bge-m3`, can have several builds, and one of them is
the current one. A searcher looks up the current build of each of its specs once, when its
setup loads, and keeps that build until the setup loads again. A run of the builder on
the same build changes the entries that the searcher reads at once, while the revision
that the fingerprint records changes only when the setup loads again.

`explorer.indexes.current` and `explorer.indexes.dense` implement them over PostgreSQL, and
`explorer.testing.fake_index` in memory, so a search runs in a test without a database.
"""

from collections.abc import Sequence
from typing import Protocol

from explorer.indexes.builds import IndexBuild
from explorer.indexes.dense import NearestChunk
from explorer.models.embedding import EncoderSpec, Vector
from explorer.models.reference import ReferenceOutputs


class DenseIndex(Protocol):
    """The vectors of the chunks in one index build, which `source.dense.v1` searches."""

    @property
    def index_build(self) -> IndexBuild:
        """Return the build and the revision of its entries, which the fingerprint records."""
        ...

    @property
    def encoder(self) -> EncoderSpec:
        """Return the encoder that embedded the chunks, which has to embed the query too."""
        ...

    @property
    def reference_outputs(self) -> ReferenceOutputs:
        """Return the vectors that the encoder gave the reference texts for this build.

        The encoder that embeds queries for the index has to give the same vectors, or
        a query would land among chunks of another model.
        """
        ...

    def find_nearest(
        self, vector: Vector, count: int, ef_search: int | None = None
    ) -> Sequence[NearestChunk]:
        """Return at most `count` chunks with a high cosine with `vector`, the best first.

        Of chunks with an equal score the lower chunk id comes first. An index may search
        approximately, as HNSW does, and miss a chunk that a search of every entry returns.
        `ef_search` sets the length of the candidate list of such a search, from 1 to 1000,
        and `None` leaves it to the index. An index that compares every entry ignores it.
        """
        ...


class CurrentBuilds(Protocol):
    """The current build of each index spec, which a searcher looks up when its setup loads."""

    def find_dense_index(self, name: str) -> DenseIndex:
        """Return the `DenseIndex` over the current build of the spec `name`.

        Raises:
            ConfigurationError: The spec has no finished build, or its current build cannot
                be read as a dense index.
            Unavailable: The index builds cannot be read now.
        """
        ...
