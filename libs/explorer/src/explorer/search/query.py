"""The query that a searcher and its steps read, made by `QueryAnalyzer` from the typed text.

A setup can search indexes of several encoders, so a query holds one vector for each of
them, and a step takes the vector from the encoder of its index. The analyzer embeds the
query before the search, so no step embeds it again.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from explorer.domain import Language
from explorer.models.embedding import EncoderSpec, Vector


@dataclass(frozen=True, slots=True)
class Query:
    """The text of a query with its language and its vectors."""

    text: str
    # The language of the user interface that sent the query, None when the client sent none.
    ui_language: Language | None
    # Czech or English, or None for a name, a code or a formula.
    language: Language | None
    # The share of words in the query that the dictionary of `language` knows, 0 when it is None.
    confidence: float
    # One vector for each encoder whose index the setup searches, by `EncoderSpec.key`.
    embeddings: Mapping[str, Vector]

    def find_embedding(self, encoder: EncoderSpec) -> Vector:
        """Return the vector that `encoder` computed for the query.

        Raises:
            ValueError: The analyzer did not embed the query with `encoder`.
        """
        try:
            return self.embeddings[encoder.key]
        except KeyError:
            # `load_setup` collects the encoder of every index, so a missing one is a bug.
            raise ValueError(f"the query has no embedding of {encoder.name}") from None
