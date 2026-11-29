"""The candidate source `source.dense.v1`: chunks nearest to the query in a dense index."""

from collections.abc import Mapping, Sequence
from typing import override

from pydantic import Field

from explorer.config import ConfigModel
from explorer.registry import Factory
from explorer.search.builds import DenseIndex
from explorer.search.candidates import Ranking, Unit
from explorer.search.query import Query
from explorer.search.steps import Step


class DenseParams(ConfigModel):
    """Parameters of the dense source."""

    # The name of an index spec, whose current build it searches.
    index: str = Field(min_length=1)
    # How many chunks it returns. Experiment 05 aggregated the best 200.
    depth: int = Field(default=200, ge=1)


class DenseSource(Step):
    """Returns the chunks nearest to the embedding of the query by the encoder of the index."""

    def __init__(self, params: DenseParams) -> None:
        self._params = params

    @property
    @override
    def inputs(self) -> tuple[str, ...]:
        """Return no steps, a source reads none."""
        return ()

    @property
    @override
    def indexes(self) -> frozenset[str]:
        """Return the index spec it searches."""
        return frozenset({self._params.index})

    @override
    def unit(self, inputs: Sequence[Unit]) -> Unit:
        """Return chunks."""
        return Unit.CHUNKS

    @override
    def run(
        self, query: Query, inputs: Sequence[Ranking], indexes: Mapping[str, DenseIndex]
    ) -> Ranking:
        """Return the chunks of the index nearest to the query, embedded by its encoder."""
        index = indexes[self._params.index]
        return index.nearest(query.embedding(index.encoder), self._params.depth)


FACTORY = Factory(
    params_model=DenseParams,
    build=DenseSource,
    contract_params=DenseParams(index="chunks.fake", depth=5),
)
