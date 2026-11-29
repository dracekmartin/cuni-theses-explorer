"""`encode`, the only call of `SentenceTransformer.encode`, kept apart for the type checker.

The inputs of `SentenceTransformer.encode` include Pillow images, and Pillow is not
installed, so pyright sees the method as partly unknown. Only this module turns that
report off.
"""
# pyright: reportUnknownMemberType=false

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from explorer.models.embedding import Vectors

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


def encode(model: "SentenceTransformer", texts: Sequence[str], batch_size: int) -> Vectors:
    """Return one float32 vector of norm 1 per text, in the order of `texts`, which is not empty."""
    vectors = model.encode(
        list(texts),
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    # On the GPU the model normalizes in float16, and a vector times itself missed 1 by 2e-4.
    floats = np.asarray(vectors, dtype=np.float32)
    return floats / np.linalg.norm(floats, axis=1, keepdims=True)
