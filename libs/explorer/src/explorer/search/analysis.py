"""The query analyzer: the language of a query and one vector from each encoder of a setup.

The analysis runs once per query, before the searcher, so the steps of a setup share its
vectors.
"""

from collections.abc import Mapping

import simplemma

from explorer.domain import Language
from explorer.models.embedding import EmbeddingProvider
from explorer.search.query import Query

# Below half of the words known, the query is more likely a name, a code or a formula.
_KNOWN_WORDS = 0.5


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
    """Return Czech or English with the share of words in `text` that its dictionary knows.

    simplemma counts the share of words in the query that the Czech and the English
    dictionary know. The language with the larger share wins when it knows at least half of
    the words. Otherwise, and when both shares are equal, the result is `(None, 0.0)`. Slovak
    is not a choice, so a Slovak query gets Czech, English or no language.
    """
    shares = dict(simplemma.langdetect(text, lang=("cs", "en")))
    # For a text without words, such as a formula, simplemma returns only the unknown share.
    czech, english = shares.get("cs", 0.0), shares.get("en", 0.0)
    best = max(czech, english)
    if best < _KNOWN_WORDS or czech == english:
        return None, 0.0
    return (Language.CS if czech > english else Language.EN), best
