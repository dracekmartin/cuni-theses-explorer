"""The interface of embedding models. The core never imports torch, adapters do."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol, override

import numpy as np
from numpy.typing import NDArray

from explorer.domain import ConfigurationError
from explorer.registry import Kind, Need, Registration

type Vectors = NDArray[np.float32]
"""One row per text, each of length 1."""

type Vector = NDArray[np.float32]
"""The vector of one text, of length 1."""

type Device = Literal["cpu", "cuda"]
"""Where a model in the process computes, given by the deployment."""


@dataclass(frozen=True, slots=True, eq=False)
class EncoderSpec:
    """An encoder by its name in the registry and its parameters, as an index build records it.

    The device is not a parameter, so an index built on the GPU and the API on the CPU record
    the same encoder. Two specs are equal when their keys are.
    """

    name: str
    params: Mapping[str, object] = field(default_factory=dict[str, object])

    def __post_init__(self) -> None:
        """Keep a copy of the parameters, so a change of the caller's dict leaves the key alone."""
        object.__setattr__(self, "params", dict(self.params))

    @property
    def key(self) -> str:
        """Return a text that is equal for two encoders with the same name and parameters."""
        return json.dumps(
            {"name": self.name, "params": self.params}, sort_keys=True, separators=(",", ":")
        )

    @override
    def __eq__(self, other: object) -> bool:
        return isinstance(other, EncoderSpec) and other.key == self.key

    @override
    def __hash__(self) -> int:
        return hash(self.key)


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
