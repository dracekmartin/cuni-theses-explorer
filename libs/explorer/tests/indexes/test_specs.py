from pathlib import Path

import pytest

from explorer.domain import ConfigurationError
from explorer.indexes.specs import load_index_spec

_SPECS = Path(__file__).parents[4] / "config" / "index-specs"


def test_spec_of_the_repository_names_its_builder_chunking_and_encoder() -> None:
    spec = load_index_spec(_SPECS / "chunks-1000.bge-m3.toml")
    assert spec.name == "chunks-1000.bge-m3"
    assert spec.builder == "index.dense.v1"
    assert spec.params == {"chunking": "sentences_1000", "encoder": {"name": "embed.bge-m3.v1"}}


def test_spec_of_the_metadata_chunks_has_the_builder_and_encoder_of_the_body_chunks() -> None:
    body = load_index_spec(_SPECS / "chunks-1000.bge-m3.toml")
    metadata = load_index_spec(_SPECS / "metadata-cs-en.bge-m3.toml")
    assert metadata.name == "metadata-cs-en.bge-m3"
    assert metadata.builder == body.builder
    assert metadata.params == {**body.params, "chunking": "metadata_cs_en"}


def test_spec_in_a_file_of_another_name_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "other.toml"
    path.write_text('name = "chunks.fake"\nbuilder = "index.dense.v1"\n', encoding="utf-8")
    with pytest.raises(ConfigurationError, match=r"name the file chunks\.fake\.toml"):
        load_index_spec(path)


@pytest.mark.parametrize("name", ["Chunks", "chunks_1000", "chunks..fake", ""])
def test_name_with_other_than_small_letters_digits_hyphens_and_dots_is_refused(
    tmp_path: Path, name: str
) -> None:
    path = tmp_path / f"{name}.toml"
    path.write_text(f'name = "{name}"\nbuilder = "index.dense.v1"\n', encoding="utf-8")
    with pytest.raises(ConfigurationError, match="name: String should match pattern"):
        load_index_spec(path)
