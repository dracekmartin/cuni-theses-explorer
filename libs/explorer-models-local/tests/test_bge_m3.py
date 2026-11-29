import gc
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import NoReturn

import numpy as np
import pytest

from explorer.domain import ConfigurationError, Unavailable
from explorer.models.embedding import EMBEDDING
from explorer.models.reference import REFERENCE_TEXTS, SAME
from explorer.registrations import builtin_registry
from explorer.registry import Need
from explorer_models_local import bge_m3, reference
from explorer_models_local.refresh import refresh

_LONG = REFERENCE_TEXTS[-1][1]


def test_bge_m3_is_announced_as_a_real_model() -> None:
    registration = builtin_registry().get(EMBEDDING, bge_m3.NAME)
    assert registration.needs == frozenset({Need.MODEL})
    assert not registration.fake


def test_device_is_the_cpu_or_cuda() -> None:
    assert bge_m3.FACTORY.check({"device": "cuda"}, "test").device == "cuda"
    with pytest.raises(ConfigurationError, match="device"):
        bge_m3.FACTORY.check({"device": "tpu"}, "test")


def test_reference_outputs_name_the_model_and_revision_of_the_adapter() -> None:
    stored = reference.read_reference(bge_m3.NAME)
    assert (stored.model, stored.revision) == (bge_m3.MODEL, bge_m3.REVISION)
    assert [(o.kind, o.text) for o in stored.outputs] == list(REFERENCE_TEXTS)


def _offline(*_args: object, **_kwargs: object) -> NoReturn:
    raise OSError("we could not connect to the hub")


def _fake_libraries(monkeypatch: pytest.MonkeyPatch, *, gpu: bool) -> None:
    # Importing the real libraries takes 20 to 50 s, which the main job of CI would pay.
    cuda = SimpleNamespace(is_available=lambda: gpu)
    torch = SimpleNamespace(cuda=cuda, float16="float16", float32="float32")
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=_offline)
    )


def test_model_that_cannot_load_makes_the_adapter_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_libraries(monkeypatch, gpu=False)
    # The function without its cache, so a model that other tests loaded does not answer.
    with pytest.raises(Unavailable, match="cannot load BAAI/bge-m3 at 5617a9f"):
        bge_m3.load_model.__wrapped__("cpu")


def test_cuda_without_a_gpu_is_a_configuration_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_libraries(monkeypatch, gpu=False)
    with pytest.raises(ConfigurationError, match="torch finds no GPU"):
        bge_m3.load_model.__wrapped__("cuda")


def test_installation_without_torch_is_a_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # None in sys.modules makes the import fail, as when the extra is missing.
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ConfigurationError, match="extra cpu or cu126"):
        bge_m3.load_model.__wrapped__("cpu")


@pytest.fixture(scope="module")
def encoder() -> bge_m3.BgeM3Encoder:
    # The factory checks the reference outputs, so a model that computes otherwise fails here.
    return bge_m3.FACTORY.create_with_contract_params()


@pytest.mark.model
@pytest.mark.usefixtures("encoder")
def test_garbage_collection_leaves_the_loaded_model_alone() -> None:
    assert gc.get_freeze_count() > 0


@pytest.mark.model
def test_long_text_is_cut_at_512_tokens(encoder: bge_m3.BgeM3Encoder) -> None:
    tokens = bge_m3.load_model("cpu").tokenizer(_LONG)["input_ids"]
    assert len(tokens) > bge_m3.MAX_TOKENS
    vectors = encoder.embed_chunks([_LONG, f"{_LONG} Tahle věta je až za limitem."])
    assert float(np.dot(vectors[0], vectors[1])) >= 0.9999


def _store_instead(
    stored: reference.StoredReference, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reference.write_reference(bge_m3.NAME, stored, folder)
    monkeypatch.setattr(reference, "FOLDER", folder)


@pytest.mark.model
def test_changed_reference_outputs_stop_the_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stored = reference.read_reference(bge_m3.NAME)
    outputs = list(stored.outputs)
    # A query and a chunk swap their vectors, as if the model had changed.
    vectors = outputs[0].vector, outputs[3].vector
    outputs[0] = outputs[0].model_copy(update={"vector": vectors[1]})
    outputs[3] = outputs[3].model_copy(update={"vector": vectors[0]})
    _store_instead(stored.model_copy(update={"outputs": tuple(outputs)}), tmp_path, monkeypatch)
    with pytest.raises(ConfigurationError, match=r"output 0 \(query\) has .*, 3 \(chunk\)"):
        bge_m3.FACTORY.create_with_contract_params()


@pytest.mark.model
def test_reference_outputs_of_another_revision_stop_the_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stored = reference.read_reference(bge_m3.NAME)
    _store_instead(stored.model_copy(update={"revision": "0" * 40}), tmp_path, monkeypatch)
    with pytest.raises(ConfigurationError, match="stored for BAAI/bge-m3 at 0000"):
        bge_m3.FACTORY.create_with_contract_params()


@pytest.mark.model
def test_refreshed_outputs_match_the_stored_ones(tmp_path: Path) -> None:
    refresh(tmp_path)
    stored = reference.read_reference(bge_m3.NAME)
    fresh = reference.read_reference(bge_m3.NAME, tmp_path)
    assert (fresh.model, fresh.revision) == (stored.model, stored.revision)
    for new, old in zip(fresh.outputs, stored.outputs, strict=True):
        assert float(np.dot(new.vector, old.vector)) >= SAME
