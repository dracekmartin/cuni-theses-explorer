"""`QueryAnalyzer`, which `PlatformWrapper` runs once for every query before the searcher.

It finds the language of the query and embeds the query with each encoder that the setup
needs.
"""

from collections.abc import Mapping

import simplemma

from explorer.domain import Language
from explorer.models.embedding import EmbeddingProvider
from explorer.search.query import Query

# Below half of the words known, the query is more likely a name, a code or a formula.
_KNOWN_WORDS = 0.5


class QueryAnalyzer:
    """Turns the text of a query into the `Query` that the searcher of one setup reads."""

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
    """Return Czech or English with the share of the words its dictionary knows, or no language.

    Slovak is not a choice, so a Slovak query gets Czech, English or no language.
    """
    shares = dict(simplemma.langdetect(text, lang=("cs", "en")))
    # A text without words, such as a formula, gets only the share of unknown words.
    czech, english = shares.get("cs", 0.0), shares.get("en", 0.0)
    best = max(czech, english)
    if best < _KNOWN_WORDS or czech == english:
        return None, 0.0
    return (Language.CS if czech > english else Language.EN), best
