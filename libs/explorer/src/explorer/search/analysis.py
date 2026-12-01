"""The query analyzer: the language of a query and one vector from each encoder of a setup.

The analysis runs once per query, before the searcher, so the steps of a setup share its
vectors.
"""

from collections.abc import Mapping

from explorer.domain import Language
from explorer.models.embedding import EmbeddingProvider
from explorer.search.query import Query
from explorer.texts.languages import LanguageDetector

# Not Slovak: with it as a third candidate, simplemma recognized only 85.1 % of the Czech
# queries of the evaluation set v1.
QUERY_LANGUAGES = (Language.CS, Language.EN)


class QueryAnalyzer:
    """Turns the typed text into a `Query` for the searcher of one setup."""

    def __init__(
        self, encoders: Mapping[str, EmbeddingProvider], detector: LanguageDetector
    ) -> None:
        self._encoders = dict(encoders)
        self._detector = detector

    def analyze(self, text: str, ui_language: Language | None) -> Query:
        """Return the query with its language and one vector for each encoder of the setup.

        The detector of the setup chooses the language among `QUERY_LANGUAGES`, and its
        confidence goes with the query.
        """
        language, confidence = self._detector.detect(text, QUERY_LANGUAGES)
        embeddings = {
            key: encoder.embed_queries([text])[0] for key, encoder in self._encoders.items()
        }
        return Query(text, ui_language, language, confidence, embeddings)
