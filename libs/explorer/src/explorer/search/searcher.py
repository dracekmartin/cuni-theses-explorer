"""The interface of a searcher, one whole search from an analyzed query to ranked theses.

`PipelineSearcher`, which runs the steps of a setup file, is the only searcher so far. A
searcher neither checks the query nor hides theses that DSpace no longer publishes, because
`PlatformWrapper` does both around every searcher.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from explorer.search.builds import DenseIndex
from explorer.search.candidates import Ranking, ThesisRanking
from explorer.search.query import Query

# The stages that `PlatformWrapper` puts into the trace around the stages of a searcher. The
# evaluation keys the times of the stages by name, so a searcher must not use these names,
# and `SetupFile` refuses a step that has one.
ANALYSIS_STAGE = "analysis"
VISIBILITY_STAGE = "visibility"
PLATFORM_STAGES = frozenset({ANALYSIS_STAGE, VISIBILITY_STAGE})


@dataclass(frozen=True, slots=True)
class TraceEntry:
    """What one stage of a search returned and how long it took.

    Maintainers will read the trace to see why a thesis was found, the evaluation to time
    the steps.
    """

    # The name of a step in the setup, or a stage of the platform, such as `analysis`.
    stage: str
    seconds: float
    # None for a stage that returns no ranking, such as `analysis`.
    ranking: Ranking | None = None


@dataclass(frozen=True, slots=True)
class SearchResult:
    """The theses that a search found, best first, with the trace of its stages."""

    theses: ThesisRanking
    trace: tuple[TraceEntry, ...]


class Searcher(Protocol):
    """Finds ranked theses for an analyzed query."""

    @property
    def indexes(self) -> Mapping[str, DenseIndex]:
        """Return the `DenseIndex` of each index spec it searches, by spec name."""
        ...

    @property
    def settings(self) -> Mapping[str, object]:
        """Return its configuration with all defaults, as data that `json.dumps` accepts.

        The fingerprint of the setup hashes these settings.
        """
        ...

    def search(self, query: Query, limit: int) -> SearchResult:
        """Return at most `limit` theses, the best first, with the trace of its stages.

        No stage of the trace has a name from `PLATFORM_STAGES`.

        Raises:
            ValueError: `limit` is less than 1.
        """
        ...
