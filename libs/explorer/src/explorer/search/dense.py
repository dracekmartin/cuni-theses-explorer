"""The step `source.dense.v1`, which finds the chunks nearest to the query in one index.

A setup names the index spec that the step searches, such as `chunks-1000.bge-m3`. When the
setup loads, `PipelineSearcher` takes the current build of that spec and passes it to the
step with every query.
"""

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
    """The keys that a setup file gives this step, such as `index = "chunks-1000.bge-m3"`."""

    # The name of the index spec whose build it searches.
    index: str = Field(min_length=1)
    # How many chunks it returns. The search that `bge-m3-dense` reproduces kept the best 200.
    depth: int = Field(default=200, ge=1)


class DenseSource(Step):
    """Finds the chunks whose vectors are nearest to the vector of the query."""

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
    def find_output_unit(self, inputs: Sequence[Unit]) -> Unit:
        """Return chunks, which it finds without any input."""
        return Unit.CHUNKS

    @override
    def run(
        self, query: Query, inputs: Sequence[Ranking], indexes: Mapping[str, DenseIndex]
    ) -> Ranking:
        """Return the chunks nearest to the query, embedded by the encoder of the index."""
        index = indexes[self._params.index]
        return index.find_nearest(query.find_embedding(index.encoder), self._params.depth)


FACTORY = Factory(
    params_model=DenseParams,
    build=DenseSource,
    contract_params=DenseParams(index="chunks.fake", depth=5),
)
