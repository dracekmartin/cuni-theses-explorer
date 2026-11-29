"""The step `source.dense.v1`, which finds the chunks whose vectors are nearest to the query.

It searches the current build of one index spec that the setup names, such as
`chunks-1000.bge-m3`. The vector of the query comes from the encoder that embedded the
chunks of that build, so the step never compares vectors of two different models.
"""

from collections.abc import Mapping, Sequence
from typing import override

from pydantic import Field

from explorer.config import ConfigModel
from explorer.registry import Factory
from explorer.search.builds import DenseIndex
from explorer.search.candidates import RankedUnit, Ranking
from explorer.search.query import Query
from explorer.search.steps import Step


class DenseParams(ConfigModel):
    """Holds the keys of a table `[steps.<name>]` of type `source.dense.v1`, except `type`."""

    # The index spec whose current build the step searches, such as `chunks-1000.bge-m3`.
    index: str = Field(min_length=1)
    # The step returns at most this many chunks. The search that `bge-m3-dense` reproduces
    # kept 200.
    depth: int = Field(default=200, ge=1)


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
        """Return the one index spec from its keys."""
        return frozenset({self._params.index})

    @override
    def find_output_unit(self, inputs: Sequence[RankedUnit]) -> RankedUnit:
        """Return chunks."""
        return RankedUnit.CHUNKS

    @override
    def run(
        self, query: Query, inputs: Sequence[Ranking], indexes: Mapping[str, DenseIndex]
    ) -> Ranking:
        """Return at most `depth` chunks nearest to the query in the build of its index spec."""
        index = indexes[self._params.index]
        return index.find_nearest(query.find_embedding(index.encoder), self._params.depth)


FACTORY = Factory(
    params_model=DenseParams,
    build=DenseSource,
    contract_params=DenseParams(index="chunks.fake", depth=5),
)
