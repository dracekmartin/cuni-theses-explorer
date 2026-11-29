"""The interface of a step, one of the steps that `PipelineSearcher` runs for a setup.

A setup file names its steps by their type, such as `source.dense.v1`, which finds chunks,
or `aggregate.best.v1`, which turns chunks into theses. Each step reads the rankings of the
steps that it names as inputs and returns one ranking.
"""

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
        """Return the names of the index specs it searches, such as `chunks-1000.bge-m3`."""
        ...

    def find_output_unit(self, inputs: Sequence[Unit]) -> Unit:
        """Return whether it ranks chunks or theses when its inputs rank these units.

        Raises `ConfigurationError` when it cannot read them, such as theses where it needs chunks.
        """
        ...

    def run(
        self, query: Query, inputs: Sequence[Ranking], indexes: Mapping[str, DenseIndex]
    ) -> Ranking:
        """Return its ranking for the query from the rankings of its inputs and its indexes."""
        ...


STEP = Kind[Step]("step")
"""The kind under which the registry keeps the factories of steps.

A setup file names a step by its type, such as `source.dense.v1`.
"""
