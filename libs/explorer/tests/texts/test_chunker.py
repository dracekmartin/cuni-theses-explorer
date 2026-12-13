from collections import Counter
from collections.abc import Callable
from pathlib import Path

import pytest
from psycopg.types.json import Jsonb

from explorer.db.connection import DatabaseConfig, connect
from explorer.domain import BodyText, ConfigurationError, ThesisId, Version
from explorer.testing.database import TEST_PASSWORD
from explorer.texts.chunker import chunk_texts, list_chunked_versions, read_version
from explorer.texts.chunking import ChunkingConfig
from explorer.texts.storage import TextStorage

pytestmark = pytest.mark.db

_CHUNKING = ChunkingConfig(name="test", max_chars=100)
_CZECH = "Práce se zabývá vlivem teploty na růst rostlin v horských oblastech."
_ENGLISH = "The thesis studies how temperature affects the growth of plants."


def _text(number: int, version: int = 1) -> BodyText:
    return BodyText(ThesisId(f"fake-{number:04d}"), Version(version), "", 0, None)


def _storage(folder: Path, texts: dict[BodyText, str]) -> TextStorage:
    storage = TextStorage(folder)
    for text, content in texts.items():
        storage.write(text.thesis_id, text.version, content.encode("utf-8"))
    return storage


def _chunk(
    database: DatabaseConfig,
    storage: TextStorage,
    texts: list[BodyText] | None,
    chunking: ChunkingConfig = _CHUNKING,
    stopping: Callable[[], bool] = lambda: False,
) -> tuple[bool, Counter[str]]:
    counts: Counter[str] = Counter()
    with connect(database, TEST_PASSWORD) as connection:
        finished = chunk_texts(connection, chunking, storage, texts, stopping, counts)
    return finished, counts


def _chunks(database: DatabaseConfig) -> list[tuple[str, int, int, str]]:
    with connect(database, TEST_PASSWORD) as connection:
        return connection.execute(
            "SELECT thesis_id, version, position, text FROM chunks_test.chunks"
            " ORDER BY thesis_id, version, position"
        ).fetchall()


def test_texts_are_split_into_chunks(database: DatabaseConfig, tmp_path: Path) -> None:
    text = _text(1)
    storage = _storage(tmp_path, {text: f"{_CZECH} {_ENGLISH}"})
    finished, counts = _chunk(database, storage, [text])
    assert finished
    assert _chunks(database) == [("fake-0001", 1, 0, _CZECH), ("fake-0001", 1, 1, _ENGLISH)]
    assert counts["chunks"] == 2


def test_schema_made_with_languages_keeps_its_chunks_and_loses_the_languages(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    # The schema as the chunker made it while it still detected the language of a chunk.
    old_settings = {"name": "test", "max_chars": 100, "languages": ["cs", "en"]}
    with connect(database, TEST_PASSWORD) as connection:
        for statement in (
            "CREATE SCHEMA chunks_test",
            "CREATE TABLE chunks_test.settings (only_row boolean PRIMARY KEY DEFAULT true"
            " CHECK (only_row), chunking jsonb NOT NULL)",
            "CREATE TABLE chunks_test.versions (thesis_id text NOT NULL, version integer NOT NULL,"
            " chunks integer NOT NULL, chunked_at timestamptz NOT NULL DEFAULT now(),"
            " PRIMARY KEY (thesis_id, version))",
            "CREATE TABLE chunks_test.chunks (id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,"
            " thesis_id text NOT NULL, version integer NOT NULL,"
            " source text NOT NULL CHECK (source IN ('body')), position integer NOT NULL,"
            " language text, text text NOT NULL,"
            " FOREIGN KEY (thesis_id, version) REFERENCES chunks_test.versions ON DELETE CASCADE,"
            " UNIQUE (thesis_id, version, source, position))",
            "INSERT INTO chunks_test.versions (thesis_id, version, chunks)"
            " VALUES ('fake-0001', 1, 1)",
        ):
            connection.execute(statement)
        connection.execute(
            "INSERT INTO chunks_test.settings (chunking) VALUES (%s)", (Jsonb(old_settings),)
        )
        connection.execute(
            "INSERT INTO chunks_test.chunks (thesis_id, version, source, position, language, text)"
            " VALUES ('fake-0001', 1, 'body', 0, 'cs', %s)",
            (_CZECH,),
        )
    storage = _storage(tmp_path, {_text(1): _CZECH, _text(2): _ENGLISH})
    finished, counts = _chunk(database, storage, [_text(1), _text(2)])
    assert finished
    assert counts["versions_chunked"] == 1
    assert _chunks(database) == [("fake-0001", 1, 0, _CZECH), ("fake-0002", 1, 0, _ENGLISH)]
    with connect(database, TEST_PASSWORD) as connection:
        stored = connection.execute("SELECT chunking FROM chunks_test.settings").fetchone()
        column = connection.execute(
            "SELECT 1 FROM information_schema.columns"
            " WHERE table_schema = 'chunks_test' AND column_name = 'language'"
        ).fetchone()
    assert stored == ({"name": "test", "max_chars": 100},)
    assert column is None


def test_new_chunking_of_the_body_stores_the_settings_of_older_chunkers(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    # Older chunkers stored only the name and the limit, and their schemas have to stay valid.
    _chunk(database, _storage(tmp_path, {_text(1): _CZECH}), [_text(1)])
    with connect(database, TEST_PASSWORD) as connection:
        stored = connection.execute("SELECT chunking FROM chunks_test.settings").fetchone()
    assert stored == ({"name": "test", "max_chars": 100},)


def test_chunking_of_the_metadata_does_not_split_texts(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    metadata = ChunkingConfig(name="test", source="metadata")
    with pytest.raises(ValueError, match="does not split the body"):
        _chunk(database, _storage(tmp_path, {}), [], metadata)


def test_chunking_does_not_wait_for_a_reader_of_its_chunks(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    storage = _storage(tmp_path, {_text(1): _CZECH, _text(2): _ENGLISH})
    _chunk(database, storage, [_text(1)])
    with connect(database, TEST_PASSWORD) as reader, reader.transaction():
        reader.execute("SELECT count(*) FROM chunks_test.chunks").fetchone()
        with connect(database, TEST_PASSWORD) as connection:
            # A lock that the reader holds fails the run after a second instead of a hang.
            connection.execute("SET lock_timeout = '1s'")
            finished = chunk_texts(
                connection, _CHUNKING, storage, [_text(1), _text(2)], lambda: False, Counter()
            )
    assert finished


def test_chunks_of_versions_the_catalog_no_longer_lists_are_deleted(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    old, other = _text(1), _text(2)
    storage = _storage(tmp_path, {old: _CZECH, other: _ENGLISH, _text(1, 2): _ENGLISH})
    _chunk(database, storage, [old, other])
    _, counts = _chunk(database, storage, [_text(1, 2)])
    assert [(row[0], row[1]) for row in _chunks(database)] == [("fake-0001", 2)]
    assert counts["versions_deleted"] == 2


def test_catalog_without_a_snapshot_deletes_no_chunk(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    storage = _storage(tmp_path, {_text(1): _CZECH})
    _chunk(database, storage, [_text(1)])
    assert _chunk(database, storage, None)[0]
    assert len(_chunks(database)) == 1


def test_empty_list_of_the_catalog_deletes_every_chunk(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    storage = _storage(tmp_path, {_text(1): _CZECH})
    _chunk(database, storage, [_text(1)])
    _, counts = _chunk(database, storage, [])
    assert _chunks(database) == []
    assert counts["versions_deleted"] == 1


def test_listed_text_whose_file_is_missing_keeps_its_chunks(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    storage = _storage(tmp_path, {_text(1): _CZECH, _text(2): _ENGLISH})
    _chunk(database, storage, [_text(1), _text(2)])
    storage.delete(ThesisId("fake-0001"), Version(1))
    _, counts = _chunk(database, storage, [_text(1), _text(2)])
    assert [row[0] for row in _chunks(database)] == ["fake-0001", "fake-0002"]
    assert counts["versions_deleted"] == 0


def test_stop_while_deleting_leaves_the_rest_for_the_next_run(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    storage = _storage(tmp_path, {_text(1): _CZECH, _text(2): _ENGLISH, _text(3): _CZECH})
    _chunk(database, storage, [_text(1), _text(2), _text(3)])
    calls: Counter[str] = Counter()

    def after_one() -> bool:
        calls["stopping"] += 1
        return calls["stopping"] > 1

    assert not _chunk(database, storage, [_text(3)], stopping=after_one)[0]
    assert [row[0] for row in _chunks(database)] == ["fake-0002", "fake-0003"]
    assert _chunk(database, storage, [_text(3)])[0]
    assert [row[0] for row in _chunks(database)] == ["fake-0003"]


def test_listed_text_missing_from_the_storage_gets_no_chunks_yet(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    storage = _storage(tmp_path, {_text(1): _CZECH})
    _chunk(database, storage, [_text(1), _text(2)])
    assert [row[0] for row in _chunks(database)] == ["fake-0001"]


def test_empty_text_is_chunked_once_without_chunks(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    storage = _storage(tmp_path, {_text(1): "  \n "})
    _, first = _chunk(database, storage, [_text(1)])
    _, second = _chunk(database, storage, [_text(1)])
    assert _chunks(database) == []
    assert (first["versions_chunked"], second["versions_chunked"]) == (1, 0)


def test_chunking_whose_settings_changed_is_refused(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    storage = _storage(tmp_path, {_text(1): _CZECH})
    _chunk(database, storage, [_text(1)])
    changed = _CHUNKING.model_copy(update={"max_chars": 200})
    with pytest.raises(ConfigurationError, match="give it a new name"):
        _chunk(database, storage, [_text(1)], chunking=changed)


@pytest.mark.parametrize("units", [1, 2, 3])
def test_stopped_chunking_continues_to_the_same_chunks(
    database: DatabaseConfig, tmp_path: Path, units: int
) -> None:
    texts = [_text(number) for number in range(1, 5)]
    storage = _storage(tmp_path, dict.fromkeys(texts, f"{_CZECH} {_ENGLISH} {_CZECH}"))
    assert _chunk(database, storage, texts)[0]
    expected = _chunks(database)
    with connect(database, TEST_PASSWORD) as connection:
        connection.execute("DROP SCHEMA chunks_test CASCADE")
    done: Counter[str] = Counter()

    def stopping() -> bool:
        done["checks"] += 1
        return done["checks"] > units

    assert not _chunk(database, storage, texts, stopping=stopping)[0]
    assert len({row[0] for row in _chunks(database)}) == units
    _, counts = _chunk(database, storage, texts)
    assert _chunks(database) == expected
    # No version was chunked twice: the second run did only what the first left.
    assert counts["versions_chunked"] == len(texts) - units


def test_chunked_versions_and_their_chunks_are_read_back(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    storage = _storage(tmp_path, {_text(1): f"{_CZECH} {_ENGLISH}", _text(2): ""})
    _chunk(database, storage, [_text(1), _text(2)])
    with connect(database, TEST_PASSWORD) as connection:
        versions = list_chunked_versions(connection, _CHUNKING.name)
        first = read_version(connection, _CHUNKING.name, ThesisId("fake-0001"), Version(1))
        empty = read_version(connection, _CHUNKING.name, ThesisId("fake-0002"), Version(1))
        missing = read_version(connection, _CHUNKING.name, ThesisId("fake-0003"), Version(1))
    assert set(versions) == {
        (ThesisId("fake-0001"), Version(1)),
        (ThesisId("fake-0002"), Version(1)),
    }
    assert first is not None
    assert first.chunked_at == versions[ThesisId("fake-0001"), Version(1)]
    assert [(chunk.source, chunk.text) for chunk in first.chunks] == [
        ("body", _CZECH),
        ("body", _ENGLISH),
    ]
    assert empty is not None
    assert empty.chunks == ()
    assert missing is None


@pytest.mark.parametrize("name", ["never", "TEST"])
def test_chunking_that_never_ran_is_a_configuration_error(
    database: DatabaseConfig, tmp_path: Path, name: str
) -> None:
    # The chunking test exists, and PostgreSQL would find it under TEST without quotes.
    _chunk(database, _storage(tmp_path, {_text(1): _CZECH}), [_text(1)])
    with (
        connect(database, TEST_PASSWORD) as connection,
        pytest.raises(ConfigurationError, match=f"chunking {name} has no chunks"),
    ):
        list_chunked_versions(connection, name)


def test_text_with_nul_bytes_is_chunked_without_them(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    # PostgreSQL refuses NUL in a text column, and some texts from DSpace hold it.
    storage = _storage(tmp_path, {_text(1): "První\x00 věta textu. Druhá\x01 věta."})
    assert _chunk(database, storage, [_text(1)])[0]
    assert [row[3] for row in _chunks(database)] == ["První věta textu. Druhá věta."]
