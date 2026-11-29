"""The interface of embedding models. The core never imports torch, adapters do."""

from collections.abc import Mapping, Sequence
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from explorer.domain import ConfigurationError
from explorer.registry import Kind, Need, Registration

type Vectors = NDArray[np.float32]
"""One row per text, each of length 1."""

type Device = Literal["cpu", "cuda"]
"""Where a model in the process computes, given by the deployment."""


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


def create_embedding(
    registration: Registration[EmbeddingProvider],
    params: Mapping[str, object],
    source: str,
    device: Device,
) -> EmbeddingProvider:
    """Return the encoder of a registration, with the device of the deployment if it has a model.

    The same index spec serves the GPU of a build and the CPU of the API, so the device is not
    one of its parameters.
    """
    if "device" in params:
        raise ConfigurationError(f"{source}: the device comes from the deployment configuration")
    # The loaded factory, not the registration, because the registry gives every entry point
    # the need of a model before it imports one.
    factory = registration.load()
    given = {**params, "device": device} if Need.MODEL in factory.needs else params
    return factory.create(given, source)
