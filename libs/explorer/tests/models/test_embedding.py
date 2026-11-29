from collections.abc import Sequence

import numpy as np
import pytest

from explorer.config import ConfigModel
from explorer.domain import ConfigurationError
from explorer.models.embedding import (
    EMBEDDING,
    Device,
    EmbeddingProvider,
    EncoderCache,
    EncoderSpec,
    Vectors,
)
from explorer.registry import Factory, Kind, Need, Registration, Registry


class _Params(ConfigModel):
    device: Device = "cpu"


class _Sized(ConfigModel):
    dimension: int = 2


class _DeviceEncoder:
    """Remembers the device it was built for."""

    def __init__(self, params: _Params) -> None:
        self.device = params.device

    @property
    def dimension(self) -> int:
        return 2

    def embed_queries(self, texts: Sequence[str]) -> Vectors:
        return np.ones((len(texts), 2), dtype=np.float32) / np.sqrt(2)

    def embed_chunks(self, texts: Sequence[str]) -> Vectors:
        return self.embed_queries(texts)


def _registry() -> Registry:
    registry = Registry()
    model = Factory(_Params, _DeviceEncoder, _Params(), needs=frozenset({Need.MODEL}))
    registry.add(EMBEDDING, "embed.model.v1", model)
    registry.add(
        EMBEDDING,
        "embed.plain.v1",
        Factory(ConfigModel, lambda _: _DeviceEncoder(_Params()), ConfigModel()),
    )
    registry.add(
        EMBEDDING, "embed.sized.v1", Factory(_Sized, lambda _: _DeviceEncoder(_Params()), _Sized())
    )
    return registry


def _device(provider: EmbeddingProvider) -> str:
    assert isinstance(provider, _DeviceEncoder)
    return provider.device


def test_model_in_the_process_gets_the_device_of_the_deployment() -> None:
    cache = EncoderCache(_registry(), "cuda")
    assert _device(cache.get(EncoderSpec("embed.model.v1"))) == "cuda"


def test_part_without_a_model_gets_no_device() -> None:
    cache = EncoderCache(_registry(), "cuda")
    # ConfigModel forbids unknown keys, so a device in its parameters would fail here.
    assert _device(cache.get(EncoderSpec("embed.plain.v1"))) == "cpu"


def test_entry_point_whose_factory_needs_no_model_gets_no_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The registry promises a model for every entry point before it imports the factory.
    plain = Factory(ConfigModel, lambda _: _DeviceEncoder(_Params()), ConfigModel())
    registration = Registration(
        EMBEDDING, "embed.plain.v1", frozenset({Need.MODEL}), fake=False, load=lambda: plain
    )

    def promised(_kind: Kind[EmbeddingProvider], _name: str) -> Registration[EmbeddingProvider]:
        return registration

    registry = _registry()
    monkeypatch.setattr(registry, "get", promised)
    assert _device(EncoderCache(registry, "cuda").get(EncoderSpec("embed.plain.v1"))) == "cpu"


def test_encoder_is_built_once() -> None:
    cache = EncoderCache(_registry(), "cuda")
    assert cache.get(EncoderSpec("embed.model.v1")) is cache.get(EncoderSpec("embed.model.v1"))


def test_encoder_with_a_default_written_out_is_the_same_encoder() -> None:
    cache = EncoderCache(_registry(), "cpu")
    plain = cache.get(EncoderSpec("embed.sized.v1"))
    assert cache.get(EncoderSpec("embed.sized.v1", {"dimension": 2})) is plain
    assert cache.get(EncoderSpec("embed.sized.v1", {"dimension": 4})) is not plain


def test_encoders_with_the_same_parameters_in_another_order_share_a_key() -> None:
    first = EncoderSpec("embed.model.v1", {"dimension": 8, "prompt": "q"})
    second = EncoderSpec("embed.model.v1", {"prompt": "q", "dimension": 8})
    assert first.key == second.key
    assert first.key != EncoderSpec("embed.model.v1", {"dimension": 16}).key
    assert first.key != EncoderSpec("embed.other.v1", {"dimension": 8, "prompt": "q"}).key


def test_key_stays_when_the_dict_of_the_caller_changes() -> None:
    params: dict[str, object] = {"dimension": 8}
    encoder = EncoderSpec("embed.model.v1", params)
    key = encoder.key
    params["dimension"] = 16
    assert encoder.key == key


def test_equal_specs_have_one_hash() -> None:
    first = EncoderSpec("embed.model.v1", {"prompt": "q", "dimension": 8})
    second = EncoderSpec("embed.model.v1", {"dimension": 8, "prompt": "q"})
    assert first == second
    assert len({first, second}) == 1
    assert first != EncoderSpec("embed.model.v1", {"dimension": 16})


def test_device_in_the_parameters_of_an_encoder_is_a_configuration_error() -> None:
    cache = EncoderCache(_registry(), "cuda")
    with pytest.raises(ConfigurationError, match="device comes from the deployment"):
        cache.get(EncoderSpec("embed.model.v1", {"device": "cpu"}))
