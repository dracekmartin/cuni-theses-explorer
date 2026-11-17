"""A fake embedding model for tests and demonstrations without a real model."""

import hashlib
import re
import unicodedata
from collections.abc import Sequence

import numpy as np
from pydantic import Field

from explorer.config import ConfigModel
from explorer.models.embedding import Vectors
from explorer.registry import Factory

_WORD = re.compile(r"\w+")


class FakeEncoderParams(ConfigModel):
    """Parameters of the fake encoder."""

    dimension: int = Field(default=256, ge=2, le=4096)


class FakeEncoder:
    """Embeds a text as the counts of its words, each hashed to one dimension, normalized.

    Texts that share words get similar vectors, so a test of ranking means something.
    """

    def __init__(self, params: FakeEncoderParams) -> None:
        self._dimension = params.dimension

    @property
    def dimension(self) -> int:
        """Return the length of every vector."""
        return self._dimension

    def embed_queries(self, texts: Sequence[str]) -> Vectors:
        """Return one vector per query."""
        return self._embed(texts)

    def embed_chunks(self, texts: Sequence[str]) -> Vectors:
        """Return one vector per chunk."""
        return self._embed(texts)

    def _embed(self, texts: Sequence[str]) -> Vectors:
        vectors = np.zeros((len(texts), self._dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            # Text from a PDF often has a letter and its accent as two characters.
            words = _WORD.findall(unicodedata.normalize("NFC", text).casefold())
            # A text without words counts as one empty word, so its vector has length 1 too.
            for word in words or [""]:
                vectors[row, self._slot(word)] += 1.0
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / norms

    def _slot(self, word: str) -> int:
        # hash() changes with every process, a digest stays the same everywhere.
        digest = hashlib.blake2b(word.encode(), digest_size=8).digest()
        return int.from_bytes(digest) % self._dimension


FACTORY = Factory(
    params_model=FakeEncoderParams,
    build=FakeEncoder,
    contract_params=FakeEncoderParams(dimension=16),
    fake=True,
)
