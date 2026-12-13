"""The step `source.dense.v1`, which finds the chunks whose vectors are nearest to the query.

It searches the current build of one index spec that the setup names, such as
`chunks-1000.bge-m3`. The vector of the query comes from the encoder that embedded the
chunks of that build, so the step never compares vectors of two different models.
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import override

from pydantic import Field

from explorer.config import ConfigModel
from explorer.indexes.dense import NearestChunk
from explorer.registry import Factory
from explorer.search.builds import DenseIndex
from explorer.search.candidates import ChunkRanking, ChunkSource, RankedUnit, Ranking, ScoredChunk
from explorer.search.query import Query
from explorer.search.steps import Step


class DenseParams(ConfigModel):
    """Holds the keys of a table `[steps.<name>]` of type `source.dense.v1`, except `type`."""

    # The index spec whose current build the step searches, such as `chunks-1000.bge-m3`.
    index: str = Field(min_length=1)
    # The step returns at most this many chunks. The search that `bge-m3-dense` reproduces
    # kept 200.
    depth: int = Field(default=200, ge=1)
    # The length of the candidate list of HNSW, `hnsw.ef_search` of pgvector, which allows
    # at most 1000. A longer list misses fewer of the nearest chunks and takes longer. The
    # key exists because a larger `depth` would also pass more chunks to the next step.
    # Without it the index chooses the length.
    ef_search: int | None = Field(default=None, ge=1, le=1000)


class DenseSource(Step):
    """A step `source.dense.v1` with the keys from one setup file."""

    def __init__(self, params: DenseParams) -> None:
        self._params = params

    @property
    @override
    def inputs(self) -> tuple[str, ...]:
        """Return no steps, because the step finds chunks without an input."""
        return ()

    @property
    @override
    def indexes(self) -> frozenset[str]:
        return frozenset({self._params.index})

    @override
    def find_output_unit(self, inputs: Sequence[RankedUnit]) -> RankedUnit:
        return RankedUnit.CHUNKS

    @override
    def run(
        self, query: Query, inputs: Sequence[Ranking], indexes: Mapping[str, DenseIndex]
    ) -> Ranking:
        index = indexes[self._params.index]
        vector = query.find_embedding(index.encoder)
        nearest = index.find_nearest(vector, self._params.depth, self._params.ef_search)
        return rank_nearest_chunks(nearest)


def rank_nearest_chunks(chunks: Iterable[NearestChunk]) -> ChunkRanking:
    """Return the chunks that a `DenseIndex` found as a ranking of the search.

    Raises:
        ValueError: A chunk comes from a source other than `body` or `metadata`.
    """
    return ChunkRanking.from_chunks(
        ScoredChunk(chunk.chunk_id, chunk.thesis_id, chunk.version, _source(chunk), chunk.score)
        for chunk in chunks
    )


def _source(chunk: NearestChunk) -> ChunkSource:
    # The index keeps the source as text, and the search knows only these two.
    if chunk.source == "body" or chunk.source == "metadata":
        return chunk.source
    raise ValueError(f"chunk {chunk.chunk_id} comes from the unknown source {chunk.source!r}")


FACTORY = Factory(
    params_model=DenseParams,
    build=DenseSource,
    contract_params=DenseParams(index="chunks.fake", depth=5),
)
