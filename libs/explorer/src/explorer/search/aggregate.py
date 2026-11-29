"""The step `aggregate.best.v1`, which turns the chunks of one input step into theses.

A thesis gets the score of its best chunk, so a thesis with one very close chunk ranks
above a thesis with many fairly close ones.
"""

from collections.abc import Mapping, Sequence
from typing import override

from pydantic import Field

from explorer.config import ConfigModel
from explorer.domain import ConfigurationError, ThesisId
from explorer.registry import Factory
from explorer.search.builds import DenseIndex
from explorer.search.candidates import (
    ChunkRanking,
    RankedUnit,
    Ranking,
    ScoredChunk,
    ScoredThesis,
    ThesisRanking,
)
from explorer.search.query import Query
from explorer.search.steps import Step


class BestChunkParams(ConfigModel):
    """Holds the keys of a table `[steps.<name>]` of type `aggregate.best.v1`, except `type`."""

    # The name of the step whose chunks it reads, such as `chunks` in `bge-m3-dense.toml`.
    input: str = Field(min_length=1)


class BestChunkAggregation(Step):
    """A step `aggregate.best.v1` with the keys from one setup file."""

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
        """Return no index spec, because the step reads only its input."""
        return frozenset()

    @override
    def find_output_unit(self, inputs: Sequence[RankedUnit]) -> RankedUnit:
        """Return theses, or raise `ConfigurationError` when its input does not rank chunks."""
        if list(inputs) != [RankedUnit.CHUNKS]:
            raise ConfigurationError(f"aggregate.best.v1 needs chunks from {self._params.input}")
        return RankedUnit.THESES

    @override
    def run(
        self, query: Query, inputs: Sequence[Ranking], indexes: Mapping[str, DenseIndex]
    ) -> Ranking:
        """Return the theses of the chunks in its input, ranked by `rank_by_best_chunk`."""
        (ranking,) = inputs
        if not isinstance(ranking, ChunkRanking):
            raise TypeError("aggregate.best.v1 got theses, the setup loader checks the units")
        return rank_by_best_chunk(ranking)


def rank_by_best_chunk(ranking: ChunkRanking) -> ThesisRanking:
    """Turn the ranked chunks of one search into ranked theses.

    Every thesis gets the score and the version of its best chunk, and the theses are sorted
    by that score. Each thesis carries all of its chunks from the input, best first. For
    example, chunks `a1` (0.9), `b1` (0.8) and `a2` (0.7), where the letter names the thesis,
    give thesis `a` with score 0.9 and chunks `a1`, `a2`, then thesis `b` with score 0.8 and
    chunk `b1`.
    """
    found: dict[ThesisId, list[ScoredChunk]] = {}
    # The input is sorted best first, so the first chunk of each thesis is its best.
    for chunk in ranking.candidates:
        found.setdefault(chunk.thesis_id, []).append(chunk)
    return ThesisRanking.from_theses(
        ScoredThesis(thesis_id, chunks[0].version, chunks[0].score, tuple(chunks))
        for thesis_id, chunks in found.items()
    )


FACTORY = Factory(
    params_model=BestChunkParams,
    build=BestChunkAggregation,
    contract_params=BestChunkParams(input="chunks"),
)
