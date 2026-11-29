"""The call of SentenceTransformer.encode, whose type pyright sees only in part.

The inputs of encode include images of Pillow, which is not installed, so pyright reports
the method as partially unknown.
"""
# pyright: reportUnknownMemberType=false

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from explorer.models.embedding import Vectors

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


def encode(model: "SentenceTransformer", texts: Sequence[str], batch_size: int) -> Vectors:
    """Return the vectors of the texts, normalized to length 1, as float32."""
    vectors = model.encode(
        list(texts),
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    # On the GPU the model computes in float16, whose normalization misses length 1 by 2e-4.
    floats = np.asarray(vectors, dtype=np.float32)
    return floats / np.linalg.norm(floats, axis=1, keepdims=True)
