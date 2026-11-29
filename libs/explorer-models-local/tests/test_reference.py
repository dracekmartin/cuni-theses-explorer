from pathlib import Path

import pytest

from explorer.domain import ConfigurationError
from explorer.models.reference import compute_reference_outputs
from explorer.testing.fake_encoder import FakeEncoder, FakeEncoderParams
from explorer_models_local import bge_m3
from explorer_models_local.reference import (
    StoredReference,
    check_stored_reference,
    read_reference,
    stored_names,
    write_reference,
)

_ENCODER = FakeEncoder(FakeEncoderParams(dimension=8))


def _stored() -> StoredReference:
    outputs = compute_reference_outputs(_ENCODER).outputs
    return StoredReference(model="fake/model", revision="fake-revision", outputs=outputs)


def test_written_reference_reads_back_the_same(tmp_path: Path) -> None:
    write_reference("embed.fake.v1", _stored(), tmp_path)
    assert read_reference("embed.fake.v1", tmp_path) == _stored()


def test_every_adapter_of_the_package_has_reference_outputs() -> None:
    assert stored_names() == (bge_m3.NAME,)


def test_missing_file_is_a_configuration_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="cannot read the reference outputs"):
        read_reference("embed.missing.v1", tmp_path)


def test_file_that_is_not_an_object_is_a_configuration_error(tmp_path: Path) -> None:
    (tmp_path / "embed.list.v1.json").write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="not a JSON object"):
        read_reference("embed.list.v1", tmp_path)


def test_file_without_a_revision_is_a_configuration_error(tmp_path: Path) -> None:
    (tmp_path / "embed.bad.v1.json").write_text('{"model": "m", "outputs": []}', encoding="utf-8")
    with pytest.raises(ConfigurationError, match="revision"):
        read_reference("embed.bad.v1", tmp_path)


def test_stored_reference_passes_for_the_encoder_that_computed_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_reference("embed.fake.v1", _stored(), tmp_path)
    monkeypatch.setattr("explorer_models_local.reference.FOLDER", tmp_path)
    check_stored_reference(_ENCODER, "embed.fake.v1", "fake/model", "fake-revision")
    with pytest.raises(ConfigurationError, match="the encoder loads fake/model at other"):
        check_stored_reference(_ENCODER, "embed.fake.v1", "fake/model", "other")
