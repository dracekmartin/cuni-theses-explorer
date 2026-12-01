import gzip
import hashlib
from datetime import UTC, datetime
from pathlib import Path

import pytest

from explorer.cluster_jobs.shards import (
    ExportManifest,
    ShardText,
    hash_text,
    read_export_manifest,
    read_shard,
    shard_name,
    write_export_manifest,
    write_shard,
)
from explorer.domain import ChunkId, ConfigurationError
from explorer.indexes.specs import IndexSpec
from explorer.models.embedding import EncoderSpec

_TEXTS = [
    ShardText(
        chunk_id=ChunkId(7),
        kind="chunk",
        text_hash=hash_text("Práce o suchu."),
        text="Práce o suchu.",
    ),
    ShardText(chunk_id=None, kind="query", text_hash=hash_text("sucho"), text="sucho"),
]


def test_hash_of_a_text_is_its_sha256_in_utf8() -> None:
    assert hash_text("a") == "ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb"
    assert hash_text("č") == hashlib.sha256("č".encode()).hexdigest()


def test_shard_names_sort_in_the_order_of_their_numbers() -> None:
    assert [shard_name(number) for number in (0, 9, 10, 42)] == [
        "00000.jsonl.gz",
        "00009.jsonl.gz",
        "00010.jsonl.gz",
        "00042.jsonl.gz",
    ]


def test_shard_is_read_back_with_its_texts_in_order(tmp_path: Path) -> None:
    shard = write_shard(tmp_path / shard_name(0), _TEXTS)
    assert shard.name == "00000.jsonl.gz"
    assert shard.texts == 2
    assert shard.sha256 == hashlib.sha256((tmp_path / shard.name).read_bytes()).hexdigest()
    assert read_shard(tmp_path, shard) == _TEXTS


@pytest.mark.parametrize("separator", [chr(0x2028), chr(0x2029), chr(0x85), chr(0x0B), chr(0x0D)])
def test_text_with_a_separator_of_lines_stays_one_text(tmp_path: Path, separator: str) -> None:
    text = f"První řádek{separator}druhý řádek"
    texts = [ShardText(chunk_id=ChunkId(1), kind="chunk", text_hash=hash_text(text), text=text)]
    shard = write_shard(tmp_path / shard_name(0), texts)
    assert read_shard(tmp_path, shard) == texts


def test_same_texts_give_the_same_bytes(tmp_path: Path) -> None:
    first = write_shard(tmp_path / "a.jsonl.gz", _TEXTS)
    second = write_shard(tmp_path / "b.jsonl.gz", _TEXTS)
    assert first.sha256 == second.sha256


def test_shard_is_one_json_object_per_line(tmp_path: Path) -> None:
    shard = write_shard(tmp_path / shard_name(0), _TEXTS[:1])
    line = gzip.decompress((tmp_path / shard.name).read_bytes()).decode("utf-8")
    assert line == (
        '{"chunk_id":7,"kind":"chunk",'
        f'"text_hash":"{hash_text("Práce o suchu.")}","text":"Práce o suchu."}}\n'
    )


def test_shard_damaged_on_the_way_is_refused(tmp_path: Path) -> None:
    shard = write_shard(tmp_path / shard_name(0), _TEXTS)
    path = tmp_path / shard.name
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ConfigurationError, match="SHA-256 differs"):
        read_shard(tmp_path, shard)


def test_missing_shard_is_a_configuration_error(tmp_path: Path) -> None:
    shard = write_shard(tmp_path / shard_name(0), _TEXTS)
    (tmp_path / shard.name).unlink()
    with pytest.raises(ConfigurationError, match="cannot read the shard"):
        read_shard(tmp_path, shard)


def test_line_that_is_no_text_names_its_number_without_the_text(tmp_path: Path) -> None:
    content = gzip.compress(b'{"chunk_id":1,"kind":"chunk","text_hash":"x","text":"secret"}\n')
    (tmp_path / "bad.jsonl.gz").write_bytes(content)
    shard = write_shard(tmp_path / "good.jsonl.gz", _TEXTS).model_copy(
        update={"name": "bad.jsonl.gz", "sha256": hashlib.sha256(content).hexdigest()}
    )
    with pytest.raises(ConfigurationError, match=r"bad\.jsonl\.gz:1: not a text") as caught:
        read_shard(tmp_path, shard)
    assert "secret" not in str(caught.value)


def test_manifest_is_read_back(tmp_path: Path) -> None:
    spec = IndexSpec.model_validate(
        {
            "name": "chunks.fake",
            "builder": "index.dense.v1",
            "chunking": "sentences_1000",
            "encoder": {"name": "embed.fake-hash.v1", "dimension": 16},
        }
    )
    manifest = ExportManifest(
        spec=spec,
        chunking="sentences_1000",
        snapshot=3,
        encoder=EncoderSpec("embed.fake-hash.v1", {"dimension": 16}),
        chunks=1,
        theses=1,
        shards=(write_shard(tmp_path / shard_name(0), _TEXTS),),
        exported_at=datetime(2026, 12, 1, 12, 0, tzinfo=UTC),
    )
    write_export_manifest(tmp_path, manifest)
    assert read_export_manifest(tmp_path) == manifest


def test_folder_without_a_manifest_is_a_configuration_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="cannot read the manifest"):
        read_export_manifest(tmp_path)


def test_manifest_that_is_no_json_object_is_a_configuration_error(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="not a JSON object"):
        read_export_manifest(tmp_path)


def test_manifest_that_does_not_fit_is_a_configuration_error(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text('{"chunking": "x"}', encoding="utf-8")
    with pytest.raises(ConfigurationError, match="problem"):
        read_export_manifest(tmp_path)
