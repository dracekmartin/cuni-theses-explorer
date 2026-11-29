"""The interface of embedding models. The core never imports torch, adapters do."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol, override

import numpy as np
from numpy.typing import NDArray

from explorer.domain import ConfigurationError
from explorer.registry import Kind, Need, Registry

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


class EncoderCache:
    """Builds each encoder once, on the device of the deployment, so its users share one model."""

    def __init__(self, registry: Registry, device: Device) -> None:
        self._registry = registry
        self._device: Device = device
        self._built: dict[str, EmbeddingProvider] = {}

    def get(self, encoder: EncoderSpec) -> EmbeddingProvider:
        """Return the encoder, built on first use, with the device if it runs a model."""
        if "device" in encoder.params:
            raise ConfigurationError(
                f"{encoder.name}: the device comes from the deployment configuration"
            )
        # The loaded factory, not the registration, because the registry gives every entry point
        # the need of a model before it imports one.
        factory = self._registry.get(EMBEDDING, encoder.name).load()
        params = encoder.params
        if Need.MODEL in factory.needs:
            params = {**params, "device": self._device}
        # Keyed by the parameters with their defaults, so a spec that writes a default out and
        # one that leaves it out share the encoder.
        checked = factory.check(params, encoder.name).model_dump(mode="json")
        key = EncoderSpec(encoder.name, checked).key
        if key not in self._built:
            self._built[key] = factory.create(params, encoder.name)
        return self._built[key]
