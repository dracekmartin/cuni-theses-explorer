"""The query after its analysis, which every searcher and step reads.

`QueryAnalyzer` makes a `Query` from the text that a user typed, and `PipelineSearcher`
passes it to each step of the setup. A query holds one vector for each encoder that the
setup needs.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from explorer.domain import Language
from explorer.models.embedding import EncoderSpec, Vector


@dataclass(frozen=True, slots=True)
class Query:
    """The text of a query with its language and its vectors."""

    text: str
    ui_language: Language | None
    # Czech or English, or None for a name, a code or a formula.
    language: Language | None
    # The share of the words of the query that the dictionary of its language knows, 0 without one.
    confidence: float
    # By `EncoderSpec.key`, one vector for each encoder whose index the setup searches.
    embeddings: Mapping[str, Vector]

    def find_embedding(self, encoder: EncoderSpec) -> Vector:
        """Return the vector of the query from an encoder whose index the setup searches."""
        try:
            return self.embeddings[encoder.key]
        except KeyError:
            # `load_setup` collects the encoder of every index, so a missing one is a bug.
            raise ValueError(f"the query has no embedding of {encoder.name}") from None
