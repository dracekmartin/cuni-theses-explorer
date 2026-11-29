"""The aggregation `aggregate.best.v1`: each thesis by the best of its chunks."""

from collections.abc import Mapping, Sequence
from typing import override

from pydantic import Field

from explorer.config import ConfigModel
from explorer.domain import ConfigurationError, ThesisId
from explorer.registry import Factory
from explorer.search.builds import DenseIndex
from explorer.search.candidates import (
    ChunkRanking,
    Ranking,
    ScoredChunk,
    ScoredThesis,
    ThesisRanking,
    Unit,
)
from explorer.search.query import Query
from explorer.search.steps import Step


class BestChunkParams(ConfigModel):
    """Parameters of the aggregation by the best chunk."""

    # The step whose chunks it aggregates.
    input: str = Field(min_length=1)


class BestChunk(Step):
    """Ranks each thesis by the score of its best chunk, as experiment 05 did."""

    def __init__(self, params: BestChunkParams) -> None:
        self._params = params

    @property
    @override
    def inputs(self) -> tuple[str, ...]:
        """Return the step whose chunks it reads."""
        return (self._params.input,)

    @property
    @override
    def indexes(self) -> frozenset[str]:
        """Return no index, it searches none."""
        return frozenset()

    @override
    def unit(self, inputs: Sequence[Unit]) -> Unit:
        """Return theses, or raise ConfigurationError when its input does not rank chunks."""
        if list(inputs) != [Unit.CHUNKS]:
            raise ConfigurationError(f"aggregate.best.v1 needs chunks from {self._params.input}")
        return Unit.THESES

    @override
    def run(
        self, query: Query, inputs: Sequence[Ranking], indexes: Mapping[str, DenseIndex]
    ) -> Ranking:
        """Return the theses of the chunks of its input."""
        (ranking,) = inputs
        if not isinstance(ranking, ChunkRanking):
            raise TypeError("aggregate.best.v1 got theses, the setup loader checks the units")
        return best_chunk(ranking)


def best_chunk(ranking: ChunkRanking) -> ThesisRanking:
    """Return each thesis of the chunks with the score of its best chunk and all its chunks."""
    found: dict[ThesisId, list[ScoredChunk]] = {}
    # The chunks come from the best, so the first chunk of a thesis is its best.
    for chunk in ranking.candidates:
        found.setdefault(chunk.thesis_id, []).append(chunk)
    return ThesisRanking.of(
        ScoredThesis(thesis_id, chunks[0].version, chunks[0].score, tuple(chunks))
        for thesis_id, chunks in found.items()
    )


FACTORY = Factory(
    params_model=BestChunkParams,
    build=BestChunk,
    contract_params=BestChunkParams(input="chunks"),
)
