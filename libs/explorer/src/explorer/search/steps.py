"""The interface of a search step and its kind in the registry.

A setup file lists the steps of a search. Each step takes the rankings of the steps it
names as inputs, or none, and returns one ranking. For example, `source.dense.v1` finds
chunks without an input, and `aggregate.best.v1` turns the chunks of its input into theses.
"""

from collections.abc import Mapping, Sequence
from typing import Protocol

from explorer.registry import Kind
from explorer.search.builds import DenseIndex
from explorer.search.candidates import RankedUnit, Ranking
from explorer.search.query import Query


class Step(Protocol):
    """One step of a search, created from one table `[steps.<name>]` of a setup file."""

    @property
    def inputs(self) -> tuple[str, ...]:
        """Return the names of the steps whose rankings `run` gets, in this order."""
        ...

    @property
    def indexes(self) -> frozenset[str]:
        """Return the names of the index specs whose current builds `run` reads."""
        ...

    def find_output_unit(self, inputs: Sequence[RankedUnit]) -> RankedUnit:
        """Return what `run` ranks, given what each of its inputs ranks.

        Raises:
            ConfigurationError: The step cannot read these units, such as theses where it
                needs chunks.
        """
        ...

    def run(
        self, query: Query, inputs: Sequence[Ranking], indexes: Mapping[str, DenseIndex]
    ) -> Ranking:
        """Return the ranking of this step for `query`.

        Args:
            query: The query after its analysis.
            inputs: The rankings of the steps that the property `inputs` names, in its order.
            indexes: One `DenseIndex` for each index spec in the setup, by spec name, at the
                build that was current when the setup loaded. A step reads only the specs
                that its property `indexes` names.
        """
        ...


STEP = Kind[Step]("step")
"""The kind of steps in the registry, whose names setup files give as `type`."""
