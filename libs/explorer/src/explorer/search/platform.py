"""`PlatformWrapper`, the one way in which the API and the evaluation search with a setup.

Before the searcher it runs the query safety check and the query analyzer, after it the
visibility guard. The API and the evaluation will both search through it, so the
evaluation measures the same code that users search with.
"""

import time

from explorer.domain import InvalidRequest, Language
from explorer.search.analysis import QueryAnalyzer
from explorer.search.safety import MAX_QUERY_CHARACTERS, check_query
from explorer.search.searcher import ANALYSIS_STAGE, VISIBILITY_STAGE, SearchResult, TraceEntry
from explorer.search.setups import LoadedSetup
from explorer.search.visibility import AccessLookup, hide_unpublished

# The evaluation keeps 100 theses per query in its TREC runs, the rankings that it scores.
MAX_LIMIT = 100


class PlatformWrapper:
    """Searches with one loaded setup and returns only theses that DSpace publishes now."""

    def __init__(
        self,
        setup: LoadedSetup,
        access: AccessLookup,
        max_characters: int = MAX_QUERY_CHARACTERS,
    ) -> None:
        self._setup = setup
        self._analyzer = QueryAnalyzer(setup.encoders, setup.language_detector)
        self._access = access
        self._max_characters = max_characters

    @property
    def setup(self) -> LoadedSetup:
        """Return the setup whose searcher it runs."""
        return self._setup

    def search(self, text: str, ui_language: Language | None, limit: int) -> SearchResult:
        """Return at most `limit` theses that DSpace publishes now, with the trace of the search.

        The trace starts with the analysis, then has one entry for each step of the setup,
        and ends with the visibility guard.

        Raises:
            InvalidRequest: The query safety check refuses `text`, or `limit` is not between
                1 and `MAX_LIMIT`.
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
            TraceEntry(ANALYSIS_STAGE, analyzed - started),
            *result.trace,
            TraceEntry(VISIBILITY_STAGE, time.perf_counter() - searched, shown),
        )
        return SearchResult(shown, trace)
