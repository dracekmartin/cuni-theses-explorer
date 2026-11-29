from collections.abc import Sequence

import numpy as np
import pytest

from explorer.config import ConfigModel
from explorer.domain import ConfigurationError
from explorer.models.embedding import (
    EMBEDDING,
    Device,
    EmbeddingProvider,
    EncoderSpec,
    Vectors,
    create_embedding,
)
from explorer.registry import Factory, Need, Registration, Registry


class _Params(ConfigModel):
    device: Device = "cpu"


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
    return registry


def _device(provider: EmbeddingProvider) -> str:
    assert isinstance(provider, _DeviceEncoder)
    return provider.device


def test_model_in_the_process_gets_the_device_of_the_deployment() -> None:
    registration = _registry().get(EMBEDDING, "embed.model.v1")
    assert _device(create_embedding(registration, {}, "test", "cuda")) == "cuda"


def test_part_without_a_model_gets_no_device() -> None:
    registration = _registry().get(EMBEDDING, "embed.plain.v1")
    # ConfigModel forbids unknown keys, so a device in its parameters would fail here.
    assert _device(create_embedding(registration, {}, "test", "cuda")) == "cpu"


def test_entry_point_whose_factory_needs_no_model_gets_no_device() -> None:
    # The registry promises a model for every entry point before it imports the factory.
    plain = Factory(ConfigModel, lambda _: _DeviceEncoder(_Params()), ConfigModel())
    registration = Registration(
        EMBEDDING, "embed.plain.v1", frozenset({Need.MODEL}), fake=False, load=lambda: plain
    )
    assert _device(create_embedding(registration, {}, "test", "cuda")) == "cpu"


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


def test_device_in_an_index_spec_is_a_configuration_error() -> None:
    registration = _registry().get(EMBEDDING, "embed.model.v1")
    with pytest.raises(ConfigurationError, match="device comes from the deployment"):
        create_embedding(registration, {"device": "cpu"}, "test", "cuda")
