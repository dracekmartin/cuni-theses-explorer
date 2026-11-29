"""The interface of a whole search, which `PlatformWrapper` runs for every query.

A searcher gets a query after its analysis and returns ranked theses with a trace of what
each step returned. `PipelineSearcher` is the only searcher so far.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from explorer.search.builds import DenseIndex
from explorer.search.candidates import Ranking, ThesisRanking
from explorer.search.query import Query


@dataclass(frozen=True, slots=True)
class TraceEntry:
    """What one stage of a search returned and how long it took.

    Maintainers will read the trace to see why a thesis was found, the evaluation to time
    the steps.
    """

    # The name of a step in the setup, or a stage of the platform, such as `analysis`.
    stage: str
    seconds: float
    ranking: Ranking | None = None


@dataclass(frozen=True, slots=True)
class SearchResult:
    """The ranked theses of a search and the trace of how it got them."""

    theses: ThesisRanking
    trace: tuple[TraceEntry, ...]


class Searcher(Protocol):
    """Finds theses for a query after its analysis."""

    @property
    def indexes(self) -> Mapping[str, DenseIndex]:
        """Return the builds it searches, by the name of their index spec."""
        ...

    @property
    def settings(self) -> Mapping[str, object]:
        """Return its configuration with defaults as plain JSON, which the fingerprint hashes."""
        ...

    def search(self, query: Query, limit: int) -> SearchResult:
        """Return at most `limit` theses, the best first."""
        ...
