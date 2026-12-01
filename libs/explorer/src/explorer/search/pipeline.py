"""`PipelineSearcher`, which runs the steps of one setup file, and `SetupFile`, its content.

A setup file in `config/setups/`, such as `bge-m3-dense.toml`, gives each step a table
`[steps.<name>]` with its `type` and keys, names the step of the result in `output`, and
names the language detector of its queries in `[query_language]`.
A step names the steps whose rankings it reads, so the steps form a graph that ends in
`output`. A search runs every step once, after the steps it reads.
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
from explorer.search.searcher import PLATFORM_STAGES, SearchResult, TraceEntry
from explorer.search.steps import STEP, Step


class PartTable(ConfigModel):
    """Holds a table of a setup file that names a part of the registry: `type` and its keys."""

    # The factory of the part checks the other keys, so they stay as they are here.
    model_config = ConfigDict(extra="allow")

    type: str

    @property
    def params(self) -> dict[str, object]:
        """Return the keys of the table other than `type` and the name of a step."""
        return dict(self.model_extra or {})


class StepTable(PartTable):
    """Holds one table `[steps.<name>]` of a setup file: its name, `type` and other keys."""

    name: str


class SetupFile(ConfigModel):
    """The content of a setup file, such as `config/setups/bge-m3-dense.toml`.

    A step cannot have a name from `PLATFORM_STAGES`, the stages that `PlatformWrapper` adds
    to the trace.
    """

    # Equal to the name of the file without `.toml`, which `load_setup` checks.
    name: str = Field(min_length=1)
    # The step whose ranking of theses is the result.
    output: str
    steps: tuple[StepTable, ...] = Field(min_length=1)
    # The language detector of the queries, such as `language.simplemma.v1`.
    query_language: PartTable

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
    def _check_names(self) -> Self:
        names = {table.name for table in self.steps}
        if taken := sorted(names & PLATFORM_STAGES):
            listed = ", ".join(repr(name) for name in taken)
            raise ValueError(f"steps named like stages of the platform: {listed}")
        if self.output not in names:
            raise ValueError(f"the output {self.output!r} is not a step")
        return self


class PipelineSearcher:
    """The searcher of one setup file, with its steps created and its index builds looked up.

    Creating it raises `ConfigurationError` when a step type is not a registered step, the
    keys of a step are wrong, a step reads itself or a missing step, a step does not lead to
    `output`, a step cannot read the units of its inputs (such as theses where it needs
    chunks), `output` ranks chunks, or an index spec is unknown or has no finished build.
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
        # Looked up once here, so every search reads the same builds until the setup loads again.
        names = sorted({index for step in self._steps.values() for index in step.indexes})
        self._indexes = {name: builds.find_dense_index(name) for name in names}

    @property
    def indexes(self) -> Mapping[str, DenseIndex]:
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
        # The keys of an unused step would enter the fingerprint, though it never changes a result.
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
