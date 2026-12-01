"""The query analyzer: the language of a query and one vector from each encoder of a setup.

The analysis runs once per query, before the searcher, so the steps of a setup share its
vectors.
"""

from collections.abc import Mapping

from explorer.domain import Language
from explorer.models.embedding import EmbeddingProvider
from explorer.search.query import Query
from explorer.texts.languages import detect_language_and_share

_QUERY_LANGUAGES = (Language.CS, Language.EN)


class QueryAnalyzer:
    """Turns the typed text into a `Query` for the searcher of one setup."""

    def __init__(self, encoders: Mapping[str, EmbeddingProvider]) -> None:
        self._encoders = dict(encoders)

    def analyze(self, text: str, ui_language: Language | None) -> Query:
        """Return the query with its language and one vector for each encoder of the setup."""
        language, confidence = query_language(text)
        embeddings = {
            key: encoder.embed_queries([text])[0] for key, encoder in self._encoders.items()
        }
        return Query(text, ui_language, language, confidence, embeddings)


def query_language(text: str) -> tuple[Language | None, float]:
    """Return Czech, English or None for a query, and the share of words that the language knows.

    No language comes with the share 0.0. The rule is the one of `detect_language_and_share`,
    which chunks use too. Slovak is not a choice, so a Slovak query gets Czech, English or no
    language.
    """
    return detect_language_and_share(text, _QUERY_LANGUAGES)
