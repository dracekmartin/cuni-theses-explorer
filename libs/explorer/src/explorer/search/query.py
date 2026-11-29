"""A query after analysis, which every searcher and step gets."""

from collections.abc import Mapping
from dataclasses import dataclass

from explorer.domain import Language
from explorer.models.embedding import EncoderSpec, Vector


@dataclass(frozen=True, slots=True)
class Query:
    """The text of a query with its language and its embeddings."""

    text: str
    ui_language: Language | None
    # Czech or English, or None for a name, a code or a formula.
    language: Language | None
    # The share of the words of the query that the dictionary of its language knows, 0 without one.
    confidence: float
    # By the key of the encoder, only for the encoders of the indexes of the setup.
    embeddings: Mapping[str, Vector]

    def embedding(self, encoder: EncoderSpec) -> Vector:
        """Return the vector of the query from an encoder that the setup uses."""
        try:
            return self.embeddings[encoder.key]
        except KeyError:
            # The setup loader collects the encoders of every index, so this is a bug.
            raise ValueError(f"the query has no embedding of {encoder.name}") from None
