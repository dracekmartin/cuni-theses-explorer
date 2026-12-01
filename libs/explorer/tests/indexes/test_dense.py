from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from psycopg import sql
from psycopg.types.json import Jsonb

from explorer.catalog.sync import find_latest_snapshot
from explorer.db.connection import DatabaseConfig, connect
from explorer.domain import ConfigurationError, ThesisId, Version
from explorer.indexes import dense
from explorer.indexes.builders import IndexChanges
from explorer.indexes.builds import (
    find_current_build,
    find_manifest,
    schema_of_build,
    start_build,
)
from explorer.indexes.specs import IndexSpec
from explorer.models.embedding import EncoderCache
from explorer.registrations import builtin_registry
from explorer.testing import fake_encoder
from explorer.testing.corpus import CORPUS_CHUNKING, corpus_thesis, fill_chunks
from explorer.testing.database import TEST_PASSWORD
from explorer.testing.fake_dspace import FakeDspace

pytestmark = pytest.mark.db

_SPEC = IndexSpec.model_validate(
    {
        "name": "chunks.fake",
        "builder": "index.dense.v1",
        "chunking": CORPUS_CHUNKING.name,
        "encoder": {"name": "embed.fake-hash.v1", "dimension": 16},
    }
)


def _builder() -> dense.DenseBuilder:
    return dense.FACTORY.create(_SPEC.params, "test")


def _run(
    database: DatabaseConfig,
    build_id: int,
    stopping: Callable[[], bool] = lambda: False,
    vectors_from: str | None = None,
) -> tuple[bool, Counter[str]]:
    counts: Counter[str] = Counter()
    builder = _builder()
    with connect(database, TEST_PASSWORD) as connection:
        changes = builder.find_changes(connection, build_id)
        encoder = EncoderCache(builtin_registry(), "cpu").get(builder.encoder)
        finished = builder.build(
            connection, build_id, changes, encoder, stopping, counts, vectors_from=vectors_from
        )
    return finished, counts


def _start(database: DatabaseConfig) -> int:
    with connect(database, TEST_PASSWORD) as connection:
        return start_build(connection, _SPEC)


def _entries(database: DatabaseConfig, build_id: int) -> list[tuple[int, str, int, str, str]]:
    with connect(database, TEST_PASSWORD) as connection:
        return connection.execute(
            sql.SQL(
                "SELECT chunk_id, thesis_id, version, source, vector::text FROM {}.entries"
                " ORDER BY chunk_id"
            ).format(sql.Identifier(schema_of_build(build_id)))
        ).fetchall()


def _indexes(database: DatabaseConfig, build_id: int) -> list[str]:
    with connect(database, TEST_PASSWORD) as connection:
        rows = connection.execute(
            "SELECT indexname FROM pg_indexes WHERE schemaname = %s AND tablename = 'entries'"
            " ORDER BY indexname",
            (schema_of_build(build_id),),
        ).fetchall()
    return [name for (name,) in rows]


class _Questions:
    """A `stopping` that counts how often a run asks and says yes from the question `stop_at`."""

    def __init__(self, stop_at: int | None) -> None:
        self.asked = 0
        self._stop_at = stop_at

    def __call__(self) -> bool:
        self.asked += 1
        return self._stop_at is not None and self.asked >= self._stop_at


def _revision(database: DatabaseConfig, build_id: int) -> int:
    with connect(database, TEST_PASSWORD) as connection:
        manifest = find_manifest(connection, build_id)
    assert manifest is not None
    return manifest.revision


def _chunk_texts(database: DatabaseConfig) -> dict[int, str]:
    with connect(database, TEST_PASSWORD) as connection:
        rows = connection.execute("SELECT id, text FROM chunks_corpus.chunks").fetchall()
    return dict(rows)


def test_build_embeds_every_chunk_and_becomes_current(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    fill_chunks(database, FakeDspace([corpus_thesis(1), corpus_thesis(2, sentences=3)]), tmp_path)
    build_id = _start(database)
    finished, counts = _run(database, build_id)
    assert finished
    assert counts["chunks_embedded"] == 7
    assert counts["versions_added"] == 2
    assert counts["vector_indexes_created"] == 1
    assert "entries_vector" in _indexes(database, build_id)
    texts = _chunk_texts(database)
    entries = _entries(database, build_id)
    assert [(e[0], e[1], e[2], e[3]) for e in entries] == [
        (chunk_id, f"fake-000{1 if n < 4 else 2}", 1, "body") for n, chunk_id in enumerate(texts)
    ]
    encoder = fake_encoder.FACTORY.create({"dimension": 16}, "test")
    expected = encoder.embed_chunks([texts[e[0]] for e in entries])
    stored = np.array([[float(v) for v in e[4].strip("[]").split(",")] for e in entries])
    # halfvec keeps about three significant digits.
    assert np.allclose(stored, expected, atol=1e-3)
    with connect(database, TEST_PASSWORD) as connection:
        current = find_current_build(connection, _SPEC.name)
        snapshot = find_latest_snapshot(connection)
    assert current is not None
    assert current.build_id == build_id
    assert current.manifest.snapshot == snapshot
    assert current.manifest.revision == 1
    assert current.manifest.vectors_from is None
    assert (current.manifest.chunks, current.manifest.theses) == (7, 2)
    assert current.manifest.reference_outputs is not None


def test_second_run_without_changes_embeds_nothing(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    fill_chunks(database, FakeDspace([corpus_thesis(1)]), tmp_path)
    build_id = _start(database)
    _run(database, build_id)
    before = _entries(database, build_id)
    finished, counts = _run(database, build_id)
    assert finished
    assert counts == Counter()
    assert _entries(database, build_id) == before


def test_withdrawn_thesis_leaves_the_build(database: DatabaseConfig, tmp_path: Path) -> None:
    fake = FakeDspace([corpus_thesis(1), corpus_thesis(2)])
    fill_chunks(database, fake, tmp_path)
    build_id = _start(database)
    _run(database, build_id)
    fake.withdraw("fake-0001")
    fill_chunks(database, fake, tmp_path, full=True)
    with connect(database, TEST_PASSWORD) as connection:
        changes = _builder().find_changes(connection, build_id)
    assert changes.remove == ((ThesisId("fake-0001"), Version(1)),)
    assert changes.add == ()
    _, counts = _run(database, build_id)
    assert counts["versions_removed"] == 1
    assert {e[1] for e in _entries(database, build_id)} == {"fake-0002"}


def test_build_stopped_at_any_batch_continues_to_the_same_entries(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    theses = [corpus_thesis(number, sentences=9) for number in range(1, 5)]
    fill_chunks(database, FakeDspace(theses), tmp_path)
    whole = _start(database)
    counter = _Questions(stop_at=None)
    _run(database, whole, counter)
    # The run asks before each batch and before the vector index, so stopping at each
    # question covers every batch and the index.
    assert counter.asked >= 3
    for stop_at in range(1, counter.asked + 1):
        stopped = _start(database)
        finished, _ = _run(database, stopped, _Questions(stop_at))
        assert not finished
        with connect(database, TEST_PASSWORD) as connection:
            current = find_current_build(connection, _SPEC.name)
        # A stopped first run saves no manifest, so the build does not become current.
        assert current is not None
        assert current.build_id != stopped
        assert "entries_vector" not in _indexes(database, stopped)
        assert _run(database, stopped)[0]
        assert _entries(database, stopped) == _entries(database, whole)
        assert _indexes(database, stopped) == _indexes(database, whole)


def test_encoder_that_differs_from_the_start_of_the_build_is_refused(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    fill_chunks(database, FakeDspace([corpus_thesis(1)]), tmp_path)
    build_id = _start(database)
    _run(database, build_id)
    schema = sql.Identifier(schema_of_build(build_id))
    with connect(database, TEST_PASSWORD) as connection:
        stored = connection.execute(
            sql.SQL("SELECT reference_outputs FROM {}.state").format(schema)
        ).fetchone()
        assert stored is not None
        outputs = stored[0]
        # Each reference text gets the vector of the next one, as another model would give.
        vectors = [output["vector"] for output in outputs["outputs"]]
        for output, vector in zip(outputs["outputs"], vectors[1:] + vectors[:1], strict=True):
            output["vector"] = vector
        connection.execute(
            sql.SQL("UPDATE {}.state SET reference_outputs = %s").format(schema), (Jsonb(outputs),)
        )
    with pytest.raises(ConfigurationError, match="index build"):
        _run(database, build_id)


def test_revision_grows_only_with_a_run_that_changes_the_entries(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    fake = FakeDspace([corpus_thesis(1), corpus_thesis(2)])
    fill_chunks(database, fake, tmp_path)
    build_id = _start(database)
    _run(database, build_id)
    assert _revision(database, build_id) == 1
    _run(database, build_id)
    assert _revision(database, build_id) == 1
    fake.withdraw("fake-0001")
    fill_chunks(database, fake, tmp_path, full=True)
    _run(database, build_id)
    assert _revision(database, build_id) == 2


def test_changes_of_a_run_that_died_raise_the_revision_of_the_next_one(
    database: DatabaseConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeDspace([corpus_thesis(1), corpus_thesis(2)])
    fill_chunks(database, fake, tmp_path)
    build_id = _start(database)
    _run(database, build_id)
    fake.withdraw("fake-0001")
    fill_chunks(database, fake, tmp_path, full=True)

    def die(*_: object) -> None:
        raise KeyboardInterrupt

    # The run removes the thesis and dies before it saves the manifest.
    with monkeypatch.context() as patch:
        patch.setattr(dense, "_save_manifest", die)
        with pytest.raises(KeyboardInterrupt):
            _run(database, build_id)
    finished, counts = _run(database, build_id)
    assert finished
    assert counts == Counter()
    assert _revision(database, build_id) == 2


def test_version_split_again_under_the_same_number_gets_the_new_chunks(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    fake = FakeDspace([corpus_thesis(1), corpus_thesis(2)])
    fill_chunks(database, fake, tmp_path)
    build_id = _start(database)
    _run(database, build_id)
    # A locked and unlocked text keeps its version, and the chunker splits it again.
    unlocked = fake.thesis("fake-0001")
    fake.lock_text("fake-0001")
    fill_chunks(database, fake, tmp_path, full=True)
    fake.add(unlocked)
    fill_chunks(database, fake, tmp_path, full=True)
    with connect(database, TEST_PASSWORD) as connection:
        changes = _builder().find_changes(connection, build_id)
    assert changes.remove == changes.add == ((ThesisId("fake-0001"), Version(1)),)
    assert _run(database, build_id)[0]
    assert [entry[0] for entry in _entries(database, build_id)] == sorted(_chunk_texts(database))


def test_manifest_keeps_where_the_vectors_came_from_through_later_runs(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    fake = FakeDspace([corpus_thesis(1)])
    fill_chunks(database, fake, tmp_path)
    build_id = _start(database)
    _run(database, build_id, vectors_from="fake files of a cluster job")
    fake.add(corpus_thesis(2))
    fill_chunks(database, fake, tmp_path, full=True)
    # A later run embeds a new thesis with the model in the program.
    _run(database, build_id)
    with connect(database, TEST_PASSWORD) as connection:
        manifest = find_manifest(connection, build_id)
    assert manifest is not None
    assert manifest.vectors_from == "fake files of a cluster job"
    assert manifest.theses == 2


def test_vector_index_of_a_large_build_outlasts_the_statement_timeout(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    fill_chunks(database, FakeDspace([corpus_thesis(1)]), tmp_path)
    build_id = _start(database)
    builder = _builder()
    encoder = EncoderCache(builtin_registry(), "cpu").get(builder.encoder)
    nothing = IndexChanges(add=(), remove=(), snapshot=None)
    with connect(database, TEST_PASSWORD) as connection:
        # A run that stops before the index leaves the tables without it.
        assert not builder.build(connection, build_id, nothing, encoder, lambda: True, Counter())
        connection.execute(
            sql.SQL(
                "INSERT INTO {}.entries SELECT 1000000 + n, 'fake-9999', 1, 'body',"
                " ARRAY(SELECT random() + n * 0 FROM generate_series(1, 16))::halfvec"
                " FROM generate_series(1, 5000) AS n"
            ).format(sql.Identifier(schema_of_build(build_id)))
        )
        # The graph of 5,000 vectors takes far longer than this limit.
        connection.execute("SET statement_timeout = '200ms'")
        finished = builder.build(connection, build_id, nothing, encoder, lambda: False, Counter())
    assert finished
    assert "entries_vector" in _indexes(database, build_id)


def test_dense_builder_without_an_encoder_is_refused(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    fill_chunks(database, FakeDspace([corpus_thesis(1)]), tmp_path)
    build_id = _start(database)
    builder = _builder()
    with connect(database, TEST_PASSWORD) as connection:
        changes = builder.find_changes(connection, build_id)
        with pytest.raises(ValueError, match="needs an encoder"):
            builder.build(connection, build_id, changes, None, lambda: False, Counter())
