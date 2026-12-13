from collections import Counter
from collections.abc import Callable
from pathlib import Path

import pytest
from psycopg.types.json import Jsonb

from explorer.db.connection import DatabaseConfig, connect
from explorer.domain import (
    BodyText,
    ConfigurationError,
    MetadataValue,
    ThesisId,
    Version,
    VersionKey,
)
from explorer.testing.database import TEST_PASSWORD
from explorer.texts.chunker import (
    chunk_metadata,
    chunk_texts,
    list_chunked_versions,
    read_version,
)
from explorer.texts.chunking import ChunkingConfig
from explorer.texts.storage import TextStorage

pytestmark = pytest.mark.db

_CHUNKING = ChunkingConfig(name="test", max_chars=100)
_METADATA = ChunkingConfig(name="meta", source="metadata")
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


def _key(number: int, version: int = 1) -> VersionKey:
    return ThesisId(f"fake-{number:04d}"), Version(version)


def _metadata(number: int) -> tuple[MetadataValue, ...]:
    return (
        MetadataValue("dc.title", f"Název práce {number}", "cs_CZ"),
        MetadataValue("dc.title.translated", f"Title of thesis {number}", "en_US"),
        MetadataValue("uk.abstract.en", _ENGLISH, None),
    )


def _chunk_metadata(
    database: DatabaseConfig,
    versions: list[VersionKey] | None,
    catalog: dict[VersionKey, tuple[MetadataValue, ...]],
    stopping: Callable[[], bool] = lambda: False,
    chunking: ChunkingConfig = _METADATA,
) -> tuple[bool, Counter[str]]:
    counts: Counter[str] = Counter()
    with connect(database, TEST_PASSWORD) as connection:
        finished = chunk_metadata(
            connection,
            chunking,
            versions,
            lambda thesis_id, version: catalog.get((thesis_id, version)),
            stopping,
            counts,
        )
    return finished, counts


def _metadata_chunks(database: DatabaseConfig) -> list[tuple[str, int, str, int, str]]:
    with connect(database, TEST_PASSWORD) as connection:
        return connection.execute(
            "SELECT thesis_id, version, source, position, text FROM chunks_meta.chunks"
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


def test_metadata_of_a_version_becomes_its_metadata_chunks(database: DatabaseConfig) -> None:
    finished, counts = _chunk_metadata(database, [_key(1)], {_key(1): _metadata(1)})
    assert finished
    assert _metadata_chunks(database) == [
        ("fake-0001", 1, "metadata", 0, "Název práce 1"),
        ("fake-0001", 1, "metadata", 1, f"Title of thesis 1\n{_ENGLISH}"),
    ]
    assert (counts["versions_chunked"], counts["chunks"]) == (1, 2)
    with connect(database, TEST_PASSWORD) as connection:
        stored = connection.execute("SELECT chunking FROM chunks_meta.settings").fetchone()
    assert stored == ({"name": "meta", "source": "metadata", "max_chars": None},)


def test_metadata_chunks_follow_the_listed_versions(database: DatabaseConfig) -> None:
    catalog = {_key(1): _metadata(1), _key(1, 2): _metadata(5), _key(2): _metadata(2)}
    _chunk_metadata(database, [_key(1), _key(2)], catalog)
    _, counts = _chunk_metadata(database, [_key(1, 2), _key(2)], catalog)
    assert [row[:2] + row[3:] for row in _metadata_chunks(database)] == [
        ("fake-0001", 2, 0, "Název práce 5"),
        ("fake-0001", 2, 1, f"Title of thesis 5\n{_ENGLISH}"),
        ("fake-0002", 1, 0, "Název práce 2"),
        ("fake-0002", 1, 1, f"Title of thesis 2\n{_ENGLISH}"),
    ]
    assert (counts["versions_deleted"], counts["versions_chunked"]) == (1, 1)


def test_catalog_without_metadata_versions_deletes_no_metadata_chunk(
    database: DatabaseConfig,
) -> None:
    _chunk_metadata(database, [_key(1)], {_key(1): _metadata(1)})
    assert _chunk_metadata(database, None, {})[0]
    assert len(_metadata_chunks(database)) == 2


def test_version_whose_metadata_is_not_found_gets_chunks_on_a_later_run(
    database: DatabaseConfig,
) -> None:
    _chunk_metadata(database, [_key(1)], {})
    with connect(database, TEST_PASSWORD) as connection:
        assert list_chunked_versions(connection, _METADATA.name) == {}
    _chunk_metadata(database, [_key(1)], {_key(1): _metadata(1)})
    assert len(_metadata_chunks(database)) == 2


def test_version_without_titles_and_abstracts_is_chunked_once_without_chunks(
    database: DatabaseConfig,
) -> None:
    catalog = {_key(1): (MetadataValue("dc.creator", "Testová, Alena", None),)}
    _, first = _chunk_metadata(database, [_key(1)], catalog)
    _, second = _chunk_metadata(database, [_key(1)], catalog)
    assert _metadata_chunks(database) == []
    assert (first["versions_chunked"], second["versions_chunked"]) == (1, 0)


@pytest.mark.parametrize("units", [1, 2, 3])
def test_stopped_metadata_chunking_continues_to_the_same_chunks(
    database: DatabaseConfig, units: int
) -> None:
    versions = [_key(number) for number in range(1, 5)]
    catalog = {key: _metadata(number) for number, key in enumerate(versions, start=1)}
    assert _chunk_metadata(database, versions, catalog)[0]
    expected = _metadata_chunks(database)
    with connect(database, TEST_PASSWORD) as connection:
        connection.execute("DROP SCHEMA chunks_meta CASCADE")
    done: Counter[str] = Counter()

    def stopping() -> bool:
        done["checks"] += 1
        return done["checks"] > units

    assert not _chunk_metadata(database, versions, catalog, stopping)[0]
    assert len({row[0] for row in _metadata_chunks(database)}) == units
    _, counts = _chunk_metadata(database, versions, catalog)
    assert _metadata_chunks(database) == expected
    assert counts["versions_chunked"] == len(versions) - units


def test_chunking_of_the_body_does_not_chunk_the_metadata(database: DatabaseConfig) -> None:
    with pytest.raises(ValueError, match="does not chunk the metadata"):
        _chunk_metadata(database, [], {}, chunking=_CHUNKING)


def test_metadata_chunking_under_the_name_of_a_body_chunking_is_refused(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    _chunk(database, _storage(tmp_path, {_text(1): _CZECH}), [_text(1)])
    renamed = _METADATA.model_copy(update={"name": _CHUNKING.name})
    with pytest.raises(ConfigurationError, match="give it a new name"):
        _chunk_metadata(database, [], {}, chunking=renamed)
