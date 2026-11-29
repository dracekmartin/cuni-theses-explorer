"""`PlatformWrapper`, which the API and the evaluation will call for every query.

It runs around the searcher of one setup: it checks and analyzes the query, runs the
searcher and drops from the result what DSpace does not publish now.
"""

import time

from explorer.domain import InvalidRequest, Language
from explorer.search.analysis import QueryAnalyzer
from explorer.search.safety import MAX_QUERY_CHARACTERS, check_query
from explorer.search.searcher import SearchResult, TraceEntry
from explorer.search.setups import LoadedSetup
from explorer.search.visibility import AccessLookup, hide_unpublished

# The evaluation keeps 100 theses per query in its TREC runs, the rankings that it scores.
MAX_LIMIT = 100


class PlatformWrapper:
    """Checks and analyzes a query, runs the searcher and hides what DSpace does not publish."""

    def __init__(
        self,
        setup: LoadedSetup,
        access: AccessLookup,
        max_characters: int = MAX_QUERY_CHARACTERS,
    ) -> None:
        self._setup = setup
        self._analyzer = QueryAnalyzer(setup.encoders)
        self._access = access
        self._max_characters = max_characters

    @property
    def setup(self) -> LoadedSetup:
        """Return the setup whose searcher it runs."""
        return self._setup

    def search(self, text: str, ui_language: Language | None, limit: int) -> SearchResult:
        """Return at most `limit` theses that DSpace publishes now, with the trace of the search.

        Raises InvalidRequest for a query or a limit that the checks refuse.
        """
        if not 1 <= limit <= MAX_LIMIT:
            raise InvalidRequest(f"the limit has to lie between 1 and {MAX_LIMIT}")
        checked = check_query(text, self._max_characters)
        started = time.perf_counter()
        query = self._analyzer.analyze(checked, ui_language)
        analyzed = time.perf_counter()
        # More than the limit, so that theses the guard hides leave room for the next ones.
        result = self._setup.searcher.search(query, limit + MAX_LIMIT)
        searched = time.perf_counter()
        access = self._access([thesis.thesis_id for thesis in result.theses.candidates])
        shown = hide_unpublished(result.theses, access).keep_best(limit)
        trace = (
            TraceEntry("analysis", analyzed - started),
            *result.trace,
            TraceEntry("visibility", time.perf_counter() - searched, shown),
        )
        return SearchResult(shown, trace)
