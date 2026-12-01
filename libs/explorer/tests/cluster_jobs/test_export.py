from collections import Counter
from collections.abc import Callable
from pathlib import Path

import pytest

from explorer.catalog.sync import find_latest_snapshot
from explorer.cluster_jobs.export import export_chunks
from explorer.cluster_jobs.shards import ShardText, hash_text, read_export_manifest, read_shard
from explorer.db.connection import DatabaseConfig, connect
from explorer.domain import ChunkId, ConfigurationError, ThesisId
from explorer.indexes.specs import IndexSpec
from explorer.models.embedding import EncoderSpec
from explorer.models.reference import REFERENCE_TEXTS
from explorer.testing.corpus import CORPUS_CHUNKING, corpus_thesis, fill_chunks
from explorer.testing.database import TEST_PASSWORD
from explorer.testing.fake_dspace import FakeDspace

pytestmark = pytest.mark.db

_ENCODER = EncoderSpec("embed.fake-hash.v1", {"dimension": 16})
_SPEC = IndexSpec.model_validate(
    {
        "name": "chunks.fake",
        "builder": "index.dense.v1",
        "chunking": CORPUS_CHUNKING.name,
        "encoder": {"name": "embed.fake-hash.v1", "dimension": 16},
    }
)
_REFERENCE = [
    ShardText(chunk_id=None, kind=kind, text_hash=hash_text(text), text=text)
    for kind, text in REFERENCE_TEXTS
]


@pytest.fixture
def corpus(database: DatabaseConfig, tmp_path: Path) -> DatabaseConfig:
    """Two theses with four chunks each, `fake-0001` and `fake-0002`."""
    fill_chunks(database, FakeDspace([corpus_thesis(1), corpus_thesis(2)]), tmp_path / "files")
    return database


def _export(
    database: DatabaseConfig,
    folder: Path,
    *,
    scope: frozenset[ThesisId] | None = None,
    shard_size: int = 3,
    stopping: Callable[[], bool] = lambda: False,
) -> tuple[bool, Counter[str]]:
    counts: Counter[str] = Counter()
    with connect(database, TEST_PASSWORD) as connection:
        finished = export_chunks(connection, _SPEC, scope, folder, shard_size, stopping, counts)
    return finished, counts


def _stored_chunks(database: DatabaseConfig) -> list[ShardText]:
    with connect(database, TEST_PASSWORD) as connection:
        rows = connection.execute(
            "SELECT id, text FROM chunks_corpus.chunks ORDER BY thesis_id, version, position"
        ).fetchall()
    return [
        ShardText(chunk_id=ChunkId(chunk_id), kind="chunk", text_hash=hash_text(text), text=text)
        for chunk_id, text in rows
    ]


def _exported(folder: Path) -> list[list[ShardText]]:
    manifest = read_export_manifest(folder / "in")
    return [read_shard(folder / "in", shard) for shard in manifest.shards]


def _whole_export(chunks: list[ShardText]) -> list[list[ShardText]]:
    """Return the shards that a whole export of the corpus writes, three chunks in each."""
    return [
        [*chunks[0:3], *_REFERENCE],
        [*chunks[3:6], *_REFERENCE],
        [*chunks[6:8], *_REFERENCE],
    ]


def test_chunks_go_into_shards_each_ending_with_the_reference_texts(
    corpus: DatabaseConfig, tmp_path: Path
) -> None:
    finished, counts = _export(corpus, tmp_path / "run")
    chunks = _stored_chunks(corpus)
    assert len(chunks) == 8
    assert finished
    assert _exported(tmp_path / "run") == _whole_export(chunks)
    assert counts == Counter(chunks=8, theses=2, shards=3)


def test_manifest_names_the_chunking_the_snapshot_the_encoder_and_the_counts(
    corpus: DatabaseConfig, tmp_path: Path
) -> None:
    _export(corpus, tmp_path / "run")
    manifest = read_export_manifest(tmp_path / "run" / "in")
    with connect(corpus, TEST_PASSWORD) as connection:
        snapshot = find_latest_snapshot(connection)
    assert manifest.spec == _SPEC
    assert (manifest.chunking, manifest.snapshot, manifest.encoder) == (
        "corpus",
        snapshot,
        _ENCODER,
    )
    assert (manifest.chunks, manifest.theses) == (8, 2)
    assert [(shard.name, shard.texts) for shard in manifest.shards] == [
        ("00000.jsonl.gz", 10),
        ("00001.jsonl.gz", 10),
        ("00002.jsonl.gz", 9),
    ]
    assert sorted(path.name for path in (tmp_path / "run").iterdir()) == ["in"]


def test_scope_limits_the_chunks_to_its_theses(corpus: DatabaseConfig, tmp_path: Path) -> None:
    _, counts = _export(
        corpus, tmp_path / "run", scope=frozenset({ThesisId("fake-0002")}), shard_size=10
    )
    assert _exported(tmp_path / "run") == [[*_stored_chunks(corpus)[4:8], *_REFERENCE]]
    assert counts == Counter(chunks=4, theses=1, shards=1)


def test_chunks_deleted_during_the_export_are_still_exported(
    corpus: DatabaseConfig, tmp_path: Path
) -> None:
    deleted = False

    def delete_the_second_thesis() -> bool:
        # The export asks before each version, after it has listed them.
        nonlocal deleted
        if not deleted:
            with connect(corpus, TEST_PASSWORD) as other:
                other.execute("DELETE FROM chunks_corpus.versions WHERE thesis_id = 'fake-0002'")
            deleted = True
        return False

    chunks = _stored_chunks(corpus)
    finished, counts = _export(corpus, tmp_path / "run", stopping=delete_the_second_thesis)
    assert finished
    assert _exported(tmp_path / "run") == _whole_export(chunks)
    assert counts["chunks"] == 8


def test_stopped_export_leaves_nothing_and_the_next_run_exports_the_same(
    corpus: DatabaseConfig, tmp_path: Path
) -> None:
    finished, counts = _export(corpus, tmp_path / "run", stopping=lambda: True)
    assert not finished
    assert counts == Counter()
    assert list((tmp_path / "run").iterdir()) == []
    finished, counts = _export(corpus, tmp_path / "run")
    assert finished
    # No second export to compare with: it would rename a second folder of new files. On
    # Windows the rename waits while another process, such as the virus scanner, still
    # reads them. While an index build loaded the notebook, three exports in this test
    # took longer than the 120 s that pytest-timeout allows.
    assert _exported(tmp_path / "run") == _whole_export(_stored_chunks(corpus))
    assert counts == Counter(chunks=8, theses=2, shards=3)


def test_export_stopped_after_the_first_thesis_writes_no_shard_of_it(
    corpus: DatabaseConfig, tmp_path: Path
) -> None:
    questions = iter([False, True])
    finished, _ = _export(corpus, tmp_path / "run", shard_size=2, stopping=lambda: next(questions))
    assert not finished
    assert not (tmp_path / "run" / "in").exists()
    assert not (tmp_path / "run" / "in.partial").exists()


def test_leftover_of_a_failed_export_is_replaced(corpus: DatabaseConfig, tmp_path: Path) -> None:
    leftover = tmp_path / "run" / "in.partial"
    leftover.mkdir(parents=True)
    (leftover / "00000.jsonl.gz").write_bytes(b"broken")
    finished, _ = _export(corpus, tmp_path / "run")
    assert finished
    assert len(_exported(tmp_path / "run")) == 3


def test_run_folder_with_an_export_is_refused(corpus: DatabaseConfig, tmp_path: Path) -> None:
    _export(corpus, tmp_path / "run")
    with pytest.raises(ConfigurationError, match="exists already"):
        _export(corpus, tmp_path / "run")


def test_scope_without_chunks_is_a_configuration_error(
    corpus: DatabaseConfig, tmp_path: Path
) -> None:
    with pytest.raises(ConfigurationError, match="no chunks in the scope"):
        _export(corpus, tmp_path / "run", scope=frozenset({ThesisId("fake-0009")}))
    assert not (tmp_path / "run" / "in").exists()


def test_shard_without_room_for_a_chunk_is_a_programming_error(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="at least one chunk"):
        _export(database, tmp_path / "run", shard_size=0)


def test_catalog_without_a_snapshot_is_a_configuration_error(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    with pytest.raises(ConfigurationError, match="no snapshot yet"):
        _export(database, tmp_path / "run")


def test_chunking_that_never_ran_is_a_configuration_error(
    corpus: DatabaseConfig, tmp_path: Path
) -> None:
    other = IndexSpec.model_validate({**_SPEC.model_dump(), "chunking": "other"})
    with (
        connect(corpus, TEST_PASSWORD) as connection,
        pytest.raises(ConfigurationError, match="has no chunks, run explorer-batch chunk"),
    ):
        export_chunks(connection, other, None, tmp_path / "run", 3, lambda: False, Counter())


def test_spec_without_the_parameters_of_a_dense_index_is_a_configuration_error(
    corpus: DatabaseConfig, tmp_path: Path
) -> None:
    sparse = IndexSpec.model_validate(
        {"name": "chunks.sparse", "builder": "index.sparse.v1", "chunking": "corpus"}
    )
    with (
        connect(corpus, TEST_PASSWORD) as connection,
        pytest.raises(ConfigurationError, match=r"index spec chunks.sparse"),
    ):
        export_chunks(connection, sparse, None, tmp_path / "run", 3, lambda: False, Counter())
    assert not (tmp_path / "run" / "in").exists()
