"""The interface of a step of PipelineSearcher, such as a candidate source or an aggregation."""

from collections.abc import Mapping, Sequence
from typing import Protocol

from explorer.registry import Kind
from explorer.search.builds import DenseIndex
from explorer.search.candidates import Ranking, Unit
from explorer.search.query import Query


class Step(Protocol):
    """Takes the rankings of other steps, or none, and returns one ranking."""

    @property
    def inputs(self) -> tuple[str, ...]:
        """Return the names of the steps whose rankings it reads, in the order it reads them."""
        ...

    @property
    def indexes(self) -> frozenset[str]:
        """Return the names of the index specs it searches."""
        ...

    def unit(self, inputs: Sequence[Unit]) -> Unit:
        """Return what it ranks, or raise ConfigurationError when it cannot read its inputs."""
        ...

    def run(
        self, query: Query, inputs: Sequence[Ranking], indexes: Mapping[str, DenseIndex]
    ) -> Ranking:
        """Return its ranking for the query from the rankings of its inputs and its indexes."""
        ...


STEP = Kind[Step]("step")
