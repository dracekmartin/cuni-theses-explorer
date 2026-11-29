"""The interface of embedding models, the description of an encoder and the cache of encoders.

An encoder is known by its name in the registry and its parameters, never by the device it
runs on, so an index built on a GPU and a query embedded on a CPU name the same encoder.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol, override

import numpy as np
from numpy.typing import NDArray

from explorer.domain import ConfigurationError
from explorer.registry import Kind, Need, Registry

type Vectors = NDArray[np.float32]
"""One vector per row, in the order of the embedded texts.

Every vector has norm 1, so the dot product of two vectors is their cosine.
"""

type Vector = NDArray[np.float32]
"""The vector of one text, with norm 1."""

type Device = Literal["cpu", "cuda"]
"""Whether a model that runs inside the program uses the CPU (`cpu`) or an NVIDIA GPU (`cuda`)."""


@dataclass(frozen=True, slots=True, eq=False)
class EncoderSpec:
    """An encoder by its name in the registry and its parameters, as an index build records it.

    Two specs are equal when their `key` is equal, so the order of the parameters does not
    matter.
    """

    name: str
    params: Mapping[str, object] = field(default_factory=dict[str, object])

    def __post_init__(self) -> None:
        # A shallow copy, so a key that the caller later adds or removes cannot change `key`.
        object.__setattr__(self, "params", dict(self.params))

    @property
    def key(self) -> str:
        """Return the name and the parameters as JSON with sorted keys.

        For example, `{"name":"embed.fake-hash.v1","params":{"dimension":64}}`.
        """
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
    """Turns texts into vectors, so that a query and a chunk can be compared.

    Some models embed a query differently from a chunk, so the two have separate methods.
    """

    @property
    def dimension(self) -> int:
        """Return the number of components of every vector."""
        ...

    def embed_queries(self, texts: Sequence[str]) -> Vectors:
        """Return one vector per query, in the order of `texts`."""
        ...

    def embed_chunks(self, texts: Sequence[str]) -> Vectors:
        """Return one vector per chunk, in the order of `texts`."""
        ...


EMBEDDING = Kind[EmbeddingProvider]("embedding")
"""The kind of encoders in the registry, such as `embed.bge-m3.v1`."""


class EncoderCache:
    """Creates each encoder once and returns the same instance to every setup that calls `get`.

    Creating an encoder that runs a model loads the model and checks its reference outputs,
    so setups that use the same encoder do it once.
    """

    def __init__(self, registry: Registry, device: Device) -> None:
        self._registry = registry
        self._device: Device = device
        self._built: dict[str, EmbeddingProvider] = {}

    def get(self, encoder: EncoderSpec) -> EmbeddingProvider:
        """Return the encoder that `encoder` describes, created on the first request.

        The cache adds the device of the deployment to the parameters of an encoder that
        loads a model. Specs that differ only in writing out a default parameter get the
        same instance.

        Raises:
            ConfigurationError: `encoder` names a device, the registry has no such encoder,
                its parameters are wrong, or the new encoder fails its reference outputs.
            Unavailable: The model of a new encoder cannot be loaded.
        """
        if "device" in encoder.params:
            raise ConfigurationError(
                f"{encoder.name}: the device comes from the deployment configuration"
            )
        # The registry lists every entry point as needing a model without importing its code,
        # so only the loaded factory says whether this one does.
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
