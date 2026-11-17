"""The interface of embedding models. The core never imports torch, adapters do."""

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from explorer.registry import Kind

type Vectors = NDArray[np.float32]
"""One row per text, each of length 1."""


class EmbeddingProvider(Protocol):
    """Turns texts into dense vectors, so that a query and a chunk can be compared."""

    @property
    def dimension(self) -> int:
        """Return the length of every vector."""
        ...

    def embed_queries(self, texts: Sequence[str]) -> Vectors:
        """Return one vector per query."""
        ...

    def embed_chunks(self, texts: Sequence[str]) -> Vectors:
        """Return one vector per chunk."""
        ...


EMBEDDING = Kind[EmbeddingProvider]("embedding")
