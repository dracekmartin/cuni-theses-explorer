"""The sample of the whole university and the rows that the copy sends to bench-db."""

from __future__ import annotations

import hashlib
import struct
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from common import DIMENSION, _HalfvecLoader
from copy_university import choose_theses, encode_rows, read_shards

from explorer.cluster_jobs.embedding import embed_shards
from explorer.cluster_jobs.shards import (
    ExportManifest,
    ShardText,
    VectorOrigin,
    hash_text,
    shard_name,
    write_export_manifest,
    write_shard,
)
from explorer.domain import ChunkId
from explorer.indexes.specs import IndexSpec
from explorer.models.embedding import EncoderSpec
from explorer.models.reference import REFERENCE_TEXTS
from explorer.testing.fake_encoder import FakeEncoder, FakeEncoderParams

_CHUNKS = ["Fake sentence one.", "Fake sentence two.", "Fake sentence three."]


def by_hash(theses: list[str]) -> list[str]:
    return sorted(theses, key=lambda thesis: hashlib.sha256(thesis.encode()).digest())


def embed_export(run: Path) -> None:
    """Export the chunks 11, 12 and 13 in two shards with the reference texts, and embed them."""
    (run / "in").mkdir(parents=True)
    texts = [
        ShardText(chunk_id=ChunkId(11 + row), kind="chunk", text_hash=hash_text(text), text=text)
        for row, text in enumerate(_CHUNKS)
    ]
    reference = [
        ShardText(chunk_id=None, kind=kind, text_hash=hash_text(text), text=text)
        for kind, text in REFERENCE_TEXTS
    ]
    shards = (
        write_shard(run / "in" / shard_name(0), [*reference, *texts[:2]]),
        write_shard(run / "in" / shard_name(1), [texts[2], *reference]),
    )
    encoder = EncoderSpec("embed.fake-hash.v1", {"dimension": 16})
    spec = {"name": "fake", "builder": "index.dense.v1", "chunking": "test"}
    manifest = ExportManifest(
        spec=IndexSpec.model_validate(
            {**spec, "encoder": {**encoder.params, "name": encoder.name}}
        ),
        chunking="test",
        snapshot=1,
        encoder=encoder,
        chunks=len(_CHUNKS),
        theses=1,
        shards=shards,
        exported_at=datetime(2026, 12, 1, tzinfo=UTC),
    )
    write_export_manifest(run / "in", manifest)
    origin = VectorOrigin(job="1", restart=0, node="fake", gpus=(), driver=None, torch=None)
    fake = FakeEncoder(FakeEncoderParams(dimension=16))
    embed_shards(run, manifest, range(2), fake, origin, lambda: False, Counter())


def test_shards_give_the_row_and_id_of_each_chunk_without_the_reference_texts(
    tmp_path: Path,
) -> None:
    embed_export(tmp_path)
    shards = read_shards(tmp_path)
    reference = len(REFERENCE_TEXTS)
    assert [shard.chunk_ids.tolist() for shard in shards] == [[11, 12], [13]]
    assert [shard.positions.tolist() for shard in shards] == [[reference, reference + 1], [0]]


def test_a_shard_without_vectors_stops_the_copy(tmp_path: Path) -> None:
    embed_export(tmp_path)
    (tmp_path / "out" / "00001.json").unlink()
    with pytest.raises(ValueError, match="shard 1 has no vectors"):
        read_shards(tmp_path)


def test_a_sample_takes_the_targets_then_theses_by_hash_until_the_limit() -> None:
    chunks = {thesis: 10 for thesis in ["t1", "t2", "t3", "t4", "t5", "t6"]}
    others = by_hash(["t2", "t3", "t4", "t5", "t6"])
    # The target has 10 chunks and the first other thesis brings them to 20, which is enough.
    assert choose_theses(chunks, ["t1", "gone"], 15) == {"t1", others[0]}
    assert choose_theses(chunks, [], 30) == set(by_hash(list(chunks))[:3])


def test_a_corpus_without_a_limit_takes_every_thesis() -> None:
    assert choose_theses({"a": 1, "b": 2}, ["c"], None) == {"a", "b"}


def test_rows_hold_the_fields_of_entries_in_the_binary_format_of_copy() -> None:
    # Values that float16 holds exactly, so they come back as they went in.
    halves = (np.arange(2 * DIMENSION).reshape(2, DIMENSION) / 1000).astype(np.float16)
    vectors = halves.astype(np.float32)
    data = encode_rows(
        np.array([7, 9], dtype=np.int64),
        ["fake-1", "fake-22"],
        np.array([3, 1], dtype=np.int32),
        vectors,
    )
    offset = 0
    for chunk_id, thesis, version, vector in [
        (7, b"fake-1", 3, vectors[0]),
        (9, b"fake-22", 1, vectors[1]),
    ]:
        fields, length, read_id = struct.unpack_from(">hiq", data, offset)
        assert (fields, length, read_id) == (5, 8, chunk_id)
        offset += 14
        (length,) = struct.unpack_from(">i", data, offset)
        assert data[offset + 4 : offset + 4 + length] == thesis
        offset += 4 + length
        assert struct.unpack_from(">ii", data, offset) == (4, version)
        offset += 8
        assert data[offset : offset + 8] == struct.pack(">i", 4) + b"body"
        offset += 8
        (length,) = struct.unpack_from(">i", data, offset)
        loaded = _HalfvecLoader(0).load(data[offset + 4 : offset + 4 + length])
        assert loaded.tolist() == vector.tolist()
        offset += 4 + length
    assert offset == len(data)
