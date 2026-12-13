import json
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from explorer.cluster_jobs.embedding import embed_shards
from explorer.cluster_jobs.shards import (
    ExportManifest,
    ShardText,
    VectorOrigin,
    hash_text,
    read_export_manifest,
    shard_name,
    write_export_manifest,
    write_shard,
)
from explorer.cluster_jobs.stored import load_stored_vectors
from explorer.domain import ChunkId, ConfigurationError
from explorer.indexes.specs import IndexSpec
from explorer.models.embedding import EncoderSpec, Vectors
from explorer.models.reference import (
    REFERENCE_TEXTS,
    check_reference_outputs,
    compute_reference_outputs,
)
from explorer.testing.fake_encoder import FakeEncoder, FakeEncoderParams

_ENCODER = EncoderSpec("embed.fake-hash.v1", {"dimension": 16})
_SPEC = IndexSpec.model_validate(
    {
        "name": "chunks.fake-cluster",
        "builder": "index.dense.v1",
        "chunking": "test",
        "encoder": {"name": "embed.fake-hash.v1", "dimension": 16},
    }
)
_ORIGIN = VectorOrigin(
    job="7",
    restart=0,
    node="uk-g6-05",
    gpus=("NVIDIA L40S",),
    driver="615.71.09",
    torch="2.14.1+cu126",
)
_CHUNKS = [
    "Práce sleduje sucho na jižní Moravě.",
    "Výnosy pšenice klesají.",
    "Data pocházejí z pokusných polí.",
    "Práce sleduje sucho na jižní Moravě.",
]
_REFERENCE = [
    ShardText(chunk_id=None, kind=kind, text_hash=hash_text(text), text=text)
    for kind, text in REFERENCE_TEXTS
]


def _embedded_export(run_folder: Path) -> ExportManifest:
    """An export of the four chunks in two shards, embedded by the fake encoder."""
    folder = run_folder / "in"
    folder.mkdir(parents=True)
    texts = [
        ShardText(chunk_id=ChunkId(row + 1), kind="chunk", text_hash=hash_text(text), text=text)
        for row, text in enumerate(_CHUNKS)
    ]
    shards = tuple(
        write_shard(folder / shard_name(number), [*texts[2 * number : 2 * number + 2], *_REFERENCE])
        for number in range(2)
    )
    manifest = ExportManifest(
        spec=_SPEC,
        chunking="test",
        snapshot=1,
        encoder=_ENCODER,
        chunks=len(_CHUNKS),
        theses=1,
        shards=shards,
        exported_at=datetime(2026, 12, 1, tzinfo=UTC),
    )
    write_export_manifest(folder, manifest)
    encoder = FakeEncoder(FakeEncoderParams(dimension=16))
    embed_shards(run_folder, manifest, range(2), encoder, _ORIGIN, lambda: False, Counter())
    return manifest


def test_encoder_gives_each_chunk_the_vector_that_the_job_computed(tmp_path: Path) -> None:
    _embedded_export(tmp_path)
    stored = load_stored_vectors(tmp_path)
    vectors = stored.encoder.embed_chunks(_CHUNKS)
    expected = FakeEncoder(FakeEncoderParams(dimension=16)).embed_chunks(_CHUNKS)
    assert stored.encoder.dimension == 16
    assert vectors.dtype == np.float32
    assert np.allclose(vectors, expected, atol=1e-3)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6)
    assert stored.encoder.embed_queries([]).shape == (0, 16)


def test_encoder_passes_the_reference_outputs_of_the_encoder_of_the_job(tmp_path: Path) -> None:
    _embedded_export(tmp_path)
    stored = load_stored_vectors(tmp_path)
    fake = FakeEncoder(FakeEncoderParams(dimension=16))
    check_reference_outputs(stored.encoder, compute_reference_outputs(fake), "stored")


def test_text_that_the_export_does_not_hold_is_a_configuration_error(tmp_path: Path) -> None:
    _embedded_export(tmp_path)
    encoder = load_stored_vectors(tmp_path).encoder
    with pytest.raises(ConfigurationError, match="chunk that the export does not hold"):
        encoder.embed_chunks(["Pasáž, která přibyla po exportu."])
    # A text is found by its kind, so a chunk is no query.
    with pytest.raises(ConfigurationError, match="query that the export does not hold"):
        encoder.embed_queries([_CHUNKS[0]])


def test_vectors_carry_the_spec_of_the_export_and_their_origin(tmp_path: Path) -> None:
    run_folder = tmp_path / "v1"
    _embedded_export(run_folder)
    stored = load_stored_vectors(run_folder)
    assert stored.spec == _SPEC
    assert stored.origin == (
        "embed.fake-hash.v1 in 2 shards of v1, job 7 on uk-g6-05, NVIDIA L40S,"
        " driver 615.71.09, torch 2.14.1+cu126"
    )


def test_shard_without_vectors_is_a_configuration_error(tmp_path: Path) -> None:
    _embedded_export(tmp_path)
    (tmp_path / "out" / "00001.json").unlink()
    with pytest.raises(ConfigurationError, match="cannot read the vectors"):
        load_stored_vectors(tmp_path)


def test_vectors_of_another_export_are_refused(tmp_path: Path) -> None:
    manifest = _embedded_export(tmp_path)
    replaced = write_shard(tmp_path / "in" / "00001.jsonl.gz", _REFERENCE)
    other = manifest.model_copy(update={"shards": (manifest.shards[0], replaced)})
    write_export_manifest(tmp_path / "in", other)
    assert read_export_manifest(tmp_path / "in").shards[1] == replaced
    with pytest.raises(ConfigurationError, match="shard 1 has vectors of another export"):
        load_stored_vectors(tmp_path)


def test_vectors_described_with_another_encoder_are_refused(tmp_path: Path) -> None:
    _embedded_export(tmp_path)
    path = tmp_path / "out" / "00001.json"
    content = json.loads(path.read_text(encoding="utf-8"))
    content["encoder"]["params"]["dimension"] = 8
    path.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(
        ConfigurationError, match="shard 1 has vectors of another export or encoder"
    ):
        load_stored_vectors(tmp_path)


class _OtherModel:
    """The fake encoder with every vector turned around, as another version of a model."""

    def __init__(self) -> None:
        self._fake = FakeEncoder(FakeEncoderParams(dimension=16))

    @property
    def dimension(self) -> int:
        return 16

    def embed_queries(self, texts: Sequence[str]) -> Vectors:
        return -self._fake.embed_queries(texts)

    def embed_chunks(self, texts: Sequence[str]) -> Vectors:
        return -self._fake.embed_chunks(texts)


class _ModelForNewTexts:
    """Gives the reference texts the vectors of the fake encoder and other texts turned ones.

    The vectors of a text that the export holds are then told apart from those of the model.
    """

    def __init__(self) -> None:
        self._fake = FakeEncoder(FakeEncoderParams(dimension=16))
        self._reference = {text for _, text in REFERENCE_TEXTS}

    @property
    def dimension(self) -> int:
        return 16

    def embed_queries(self, texts: Sequence[str]) -> Vectors:
        return self._turned(self._fake.embed_queries(texts), texts)

    def embed_chunks(self, texts: Sequence[str]) -> Vectors:
        return self._turned(self._fake.embed_chunks(texts), texts)

    def _turned(self, vectors: Vectors, texts: Sequence[str]) -> Vectors:
        signs = np.array([1.0 if text in self._reference else -1.0 for text in texts])
        return (vectors * signs[:, np.newaxis]).astype(np.float32)


def test_encoder_with_a_model_embeds_the_texts_that_the_export_does_not_hold(
    tmp_path: Path,
) -> None:
    _embedded_export(tmp_path)
    counts: Counter[str] = Counter()
    encoder = load_stored_vectors(tmp_path).encoder.with_model(_ModelForNewTexts, counts)
    new = "Pasáž, která přibyla po exportu."
    vectors = encoder.embed_chunks([_CHUNKS[1], new, _CHUNKS[2]])
    fake = FakeEncoder(FakeEncoderParams(dimension=16))
    assert np.allclose(vectors[[0, 2]], fake.embed_chunks([_CHUNKS[1], _CHUNKS[2]]), atol=1e-3)
    assert np.allclose(vectors[1], -fake.embed_chunks([new])[0])
    # A text is found by its kind, so the model embeds a chunk that comes as a query.
    assert np.allclose(encoder.embed_queries([_CHUNKS[0]]), -fake.embed_queries([_CHUNKS[0]]))
    assert counts == Counter(texts_embedded_by_the_model=2)


def test_model_loads_only_when_a_text_that_the_export_does_not_hold_comes(
    tmp_path: Path,
) -> None:
    _embedded_export(tmp_path)
    loaded: list[_ModelForNewTexts] = []

    def load() -> _ModelForNewTexts:
        loaded.append(_ModelForNewTexts())
        return loaded[-1]

    counts: Counter[str] = Counter()
    encoder = load_stored_vectors(tmp_path).encoder.with_model(load, counts)
    encoder.embed_chunks(_CHUNKS)
    assert loaded == []
    assert counts == Counter()
    encoder.embed_chunks(["Pasáž, která přibyla po exportu."])
    encoder.embed_chunks(["Další pasáž, která přibyla po exportu."])
    assert len(loaded) == 1
    assert encoder.model() is loaded[0]


def test_encoder_without_a_model_has_no_model_to_give(tmp_path: Path) -> None:
    _embedded_export(tmp_path)
    with pytest.raises(ConfigurationError, match="no model for the texts"):
        load_stored_vectors(tmp_path).encoder.model()


def test_model_that_gives_the_reference_texts_other_vectors_is_refused(tmp_path: Path) -> None:
    _embedded_export(tmp_path)
    encoder = load_stored_vectors(tmp_path).encoder.with_model(_OtherModel, Counter())
    with pytest.raises(ConfigurationError, match="the model of the deployment"):
        encoder.embed_chunks(["Pasáž, která přibyla po exportu."])
    with pytest.raises(ConfigurationError, match="the model of the deployment"):
        encoder.model()


def test_shards_embedded_by_two_versions_of_a_model_are_refused(tmp_path: Path) -> None:
    manifest = _embedded_export(tmp_path)
    for path in (tmp_path / "out").glob("00001.*"):
        path.unlink()
    embed_shards(tmp_path, manifest, range(1, 2), _OtherModel(), _ORIGIN, lambda: False, Counter())
    with pytest.raises(ConfigurationError, match="shard 1 gives a reference text a vector"):
        load_stored_vectors(tmp_path)
