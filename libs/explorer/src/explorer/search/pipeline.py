"""`PipelineSearcher`, which runs the steps that a setup file names.

A setup is one TOML file in `config/setups/`, such as `bge-m3-dense.toml`. It lists steps,
each step names the steps whose rankings it reads, and `output` names the step whose
ranking of theses is the result. `load_setup` reads the file into `SetupFile` and builds
the searcher from it.
"""

import time
from collections.abc import Mapping
from typing import Self, cast

from pydantic import ConfigDict, Field, model_validator

from explorer.config import ConfigModel
from explorer.domain import ConfigurationError
from explorer.registry import Registry
from explorer.search.builds import CurrentBuilds, DenseIndex
from explorer.search.candidates import RankedUnit, Ranking, ThesisRanking
from explorer.search.query import Query
from explorer.search.searcher import SearchResult, TraceEntry
from explorer.search.steps import STEP, Step


class StepTable(ConfigModel):
    """One table `[steps.<name>]` of a setup file: the type of the step and its other keys."""

    # The factory of the step type checks the other keys, so they stay as they are here.
    model_config = ConfigDict(extra="allow")

    name: str
    type: str

    @property
    def params(self) -> dict[str, object]:
        """Return the keys of the table other than the name and the type."""
        return dict(self.model_extra or {})


class SetupFile(ConfigModel):
    """The content of a setup file: its name, the step of the result and the steps."""

    name: str = Field(min_length=1)
    # The step whose ranking of theses is the result.
    output: str
    steps: tuple[StepTable, ...] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _steps_from_tables(cls, content: object) -> object:
        # TOML gives a table of tables, and a configuration model holds no dict.
        fields = _as_table(content)
        if fields is None or "steps" not in fields:
            return content
        steps = _as_table(fields["steps"])
        if steps is None:
            # An array [[steps]] could name a step twice, and the last one would win.
            raise ValueError("the steps are tables [steps.<name>]")
        named: list[object] = []
        for name, value in steps.items():
            table = _as_table(value)
            if table is not None and "name" in table:
                raise ValueError(f"step {name!r} has a key name, the table gives the name")
            named.append({**table, "name": name} if table is not None else value)
        fields["steps"] = named
        return fields

    @model_validator(mode="after")
    def _check_output(self) -> Self:
        if self.output not in {table.name for table in self.steps}:
            raise ValueError(f"the output {self.output!r} is not a step")
        return self


class PipelineSearcher:
    """Runs the steps of a setup, each after the steps it reads.

    `load_setup` builds it, and `PlatformWrapper` calls `search` for every query.
    """

    def __init__(self, setup: SetupFile, registry: Registry, builds: CurrentBuilds) -> None:
        self._output = setup.output
        self._steps: dict[str, Step] = {}
        self._settings: dict[str, dict[str, object]] = {}
        for table in setup.steps:
            factory = registry.get(STEP, table.type).load()
            source = f"step {table.name!r}"
            checked = factory.check(table.params, source)
            self._steps[table.name] = factory.create(table.params, source)
            self._settings[table.name] = {"type": table.type, **checked.model_dump(mode="json")}
        self._order = _order_steps(self._steps, self._output)
        _check_units(self._steps, self._order, self._output)
        # Each name once, so every search reads the builds that served the specs at this moment.
        names = sorted({index for step in self._steps.values() for index in step.indexes})
        self._indexes = {name: builds.find_dense_index(name) for name in names}

    @property
    def indexes(self) -> Mapping[str, DenseIndex]:
        """Return the builds that its steps search, by the name of their index spec."""
        return self._indexes

    @property
    def settings(self) -> Mapping[str, object]:
        """Return the output and every step with its parameters and their defaults."""
        return {"output": self._output, "steps": self._settings}

    def search(self, query: Query, limit: int) -> SearchResult:
        """Return at most `limit` theses of the output step, with each step in the trace."""
        if limit < 1:
            raise ValueError(f"a search needs a limit of at least 1, not {limit}")
        rankings: dict[str, Ranking] = {}
        trace: list[TraceEntry] = []
        for name in self._order:
            step = self._steps[name]
            started = time.perf_counter()
            ranking = step.run(query, [rankings[i] for i in step.inputs], self._indexes)
            trace.append(TraceEntry(name, time.perf_counter() - started, ranking))
            rankings[name] = ranking
        output = rankings[self._output]
        if not isinstance(output, ThesisRanking):
            raise TypeError("the output step returned chunks, the setup loader checks the units")
        return SearchResult(output.keep_best(limit), tuple(trace))


def _as_table(value: object) -> dict[str, object] | None:
    # The keys of a TOML table are always strings.
    return dict(cast("dict[str, object]", value)) if isinstance(value, dict) else None


def _order_steps(steps: Mapping[str, Step], output: str) -> tuple[str, ...]:
    # Depth first from the output, so every step comes after the steps it reads.
    order: list[str] = []
    visiting: set[str] = set()

    def visit(name: str, reader: str) -> None:
        if name in order:
            return
        if name in visiting:
            raise ConfigurationError(f"step {name!r} reads itself through {reader!r}")
        if name not in steps:
            raise ConfigurationError(f"step {reader!r} reads {name!r}, which is not a step")
        visiting.add(name)
        for source in steps[name].inputs:
            visit(source, name)
        visiting.discard(name)
        order.append(name)

    visit(output, output)
    unused = sorted(set(steps) - set(order))
    if unused:
        # A step that the output never reads would claim a setting that the search does not use.
        raise ConfigurationError(f"steps {unused} do not lead to the output {output!r}")
    return tuple(order)


def _check_units(steps: Mapping[str, Step], order: tuple[str, ...], output: str) -> None:
    units: dict[str, RankedUnit] = {}
    for name in order:
        step = steps[name]
        try:
            units[name] = step.find_output_unit([units[source] for source in step.inputs])
        except ConfigurationError as err:
            raise ConfigurationError(f"step {name!r}: {err}") from err
    if units[output] is not RankedUnit.THESES:
        raise ConfigurationError(f"the output {output!r} ranks {units[output]}, not theses")
