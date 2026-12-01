"""`explorer-batch chunk` calls `chunk_texts`, which splits the stored texts into chunks.

Each chunking, the settings in a file of `config/chunkings/`, has its own PostgreSQL schema
`chunks_<name>` with the tables `settings`, `versions` and `chunks`. Only this module writes
it. The index builds, which turn the chunks into vectors for search, read the chunks from
there.

The catalog, the copy of the DSpace records in PostgreSQL, lists the texts that search
needs, one for the current version of each public thesis. The catalog numbers the versions
of a thesis and adds one whenever the DSpace record changes. `chunk_texts` makes the schema
hold the chunks of exactly those texts: it deletes the chunks of a version that the catalog
no longer lists and splits a listed text that has no chunks yet. The chunks of one version
are written in one transaction, so a stopped run leaves no version split in half.
"""

import logging
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from psycopg import Connection, sql
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb

from explorer.db.connection import passing_failures
from explorer.domain import BodyText, ChunkId, ConfigurationError, ThesisId, Version, VersionKey
from explorer.texts.chunking import ChunkingConfig, detect_language, split_text
from explorer.texts.storage import TextStorage

_logger = logging.getLogger(__name__)
_BODY = "body"


@dataclass(frozen=True, slots=True)
class StoredChunk:
    """A chunk of one version of a thesis as the schema of its chunking holds it."""

    chunk_id: ChunkId
    # Where the text comes from, `body` for the text of the thesis.
    source: str
    text: str


def schema_of_chunking(name: str) -> str:
    """Return the name of the PostgreSQL schema of a chunking, such as `chunks_sentences_1000`."""
    return f"chunks_{name}"


def list_chunked_versions(connection: Connection[TupleRow], name: str) -> set[VersionKey]:
    """Return the versions that the chunking `name` has split, those without chunks included.

    Raises:
        ConfigurationError: The chunking has no schema, because no run of the chunker made it.
    """
    schema = schema_of_chunking(name)
    with passing_failures(connection, "cannot read the versions of a chunking"):
        found = connection.execute(
            "SELECT 1 FROM pg_tables WHERE schemaname = %s AND tablename = 'versions'", (schema,)
        ).fetchone()
        if found is None:
            raise ConfigurationError(f"chunking {name} has no chunks, run explorer-batch chunk")
        rows = connection.execute(
            sql.SQL("SELECT thesis_id, version FROM {}.versions").format(sql.Identifier(schema))
        ).fetchall()
    return {(ThesisId(thesis_id), Version(version)) for thesis_id, version in rows}


def read_chunks(
    connection: Connection[TupleRow], name: str, thesis_id: ThesisId, version: Version
) -> list[StoredChunk]:
    """Return the chunks of one version in the chunking `name`, in the order of the text.

    A version that the chunking does not hold gives an empty list, as a version without
    chunks does.
    """
    with passing_failures(connection, "cannot read the chunks of a version"):
        rows = connection.execute(
            sql.SQL(
                "SELECT id, source, text FROM {}.chunks"
                " WHERE thesis_id = %s AND version = %s ORDER BY position"
            ).format(sql.Identifier(schema_of_chunking(name))),
            (thesis_id, version),
        ).fetchall()
    return [StoredChunk(ChunkId(chunk_id), source, text) for chunk_id, source, text in rows]


def chunk_texts(
    connection: Connection[TupleRow],
    chunking: ChunkingConfig,
    storage: TextStorage,
    texts: Sequence[BodyText] | None,
    stopping: Callable[[], bool],
    counts: Counter[str],
) -> bool:
    """Make the chunks of `chunking` match the listed texts and return False if stopped early.

    `texts` is the list from `explorer.catalog.texts.list_body_texts`. With None, which the
    catalog returns when it cannot name the texts to keep, the run chunks and deletes
    nothing. Only the chunks of versions that the list does not name are deleted, so an
    empty list deletes every chunk of the chunking. A listed text that the storage lacks
    keeps its chunks or gets none yet, so the index builds keep the vectors of a thesis
    whose file is missing. A chunking whose settings changed since its schema was made
    raises `ConfigurationError`, because its old chunks would mix with new ones.
    """
    with passing_failures(connection, "the chunker lost the database"):
        _create_or_check_schema(connection, chunking)
        if texts is None:
            _logger.warning("the catalog names no texts to keep, nothing is chunked or deleted")
            return True
        listed = {(text.thesis_id, text.version): text for text in texts}
        rows = connection.execute(
            sql.SQL("SELECT thesis_id, version FROM {}.versions").format(
                sql.Identifier(schema_of_chunking(chunking.name))
            )
        ).fetchall()
        chunked = {(ThesisId(thesis_id), Version(version)) for thesis_id, version in rows}
        for thesis_id, version in sorted(chunked - listed.keys()):
            if stopping():
                return False
            _delete_version(connection, chunking, thesis_id, version)
            counts["versions_deleted"] += 1
        for key in sorted(listed.keys() - chunked):
            if stopping():
                return False
            # Not extracted yet, or deleted by a run of extract at the same time.
            content = storage.read(*key)
            if content is None:
                continue
            counts["chunks"] += _chunk_version(connection, chunking, listed[key], content)
            counts["versions_chunked"] += 1
    return True


def _create_or_check_schema(connection: Connection[TupleRow], chunking: ChunkingConfig) -> None:
    name = sql.Identifier(schema_of_chunking(chunking.name))
    settings = chunking.model_dump(mode="json")
    with connection.transaction():
        connection.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(name))
        connection.execute(
            sql.SQL(
                "CREATE TABLE IF NOT EXISTS {}.settings ("
                " only_row boolean PRIMARY KEY DEFAULT true CHECK (only_row),"
                " chunking jsonb NOT NULL)"
            ).format(name)
        )
        connection.execute(
            sql.SQL(
                "CREATE TABLE IF NOT EXISTS {}.versions ("
                " thesis_id text NOT NULL, version integer NOT NULL, chunks integer NOT NULL,"
                " chunked_at timestamptz NOT NULL DEFAULT now(),"
                " PRIMARY KEY (thesis_id, version))"
            ).format(name)
        )
        connection.execute(
            sql.SQL(
                "CREATE TABLE IF NOT EXISTS {}.chunks ("
                " id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,"
                " thesis_id text NOT NULL, version integer NOT NULL,"
                " source text NOT NULL CHECK (source IN ('body')),"
                " position integer NOT NULL, language text, text text NOT NULL,"
                " FOREIGN KEY (thesis_id, version) REFERENCES {}.versions ON DELETE CASCADE,"
                " UNIQUE (thesis_id, version, source, position))"
            ).format(name, name)
        )
        stored = connection.execute(
            sql.SQL("SELECT chunking FROM {}.settings").format(name)
        ).fetchone()
        if stored is None:
            connection.execute(
                sql.SQL("INSERT INTO {}.settings (chunking) VALUES (%s)").format(name),
                (Jsonb(settings),),
            )
        elif stored[0] != settings:
            raise ConfigurationError(
                f"chunking {chunking.name} differs from its chunks, give it a new name"
            )


def _delete_version(
    connection: Connection[TupleRow], chunking: ChunkingConfig, thesis_id: str, version: int
) -> None:
    connection.execute(
        sql.SQL("DELETE FROM {}.versions WHERE thesis_id = %s AND version = %s").format(
            sql.Identifier(schema_of_chunking(chunking.name))
        ),
        (thesis_id, version),
    )
    _logger.debug("deleted the chunks of %s %d", thesis_id, version)


def _chunk_version(
    connection: Connection[TupleRow], chunking: ChunkingConfig, text: BodyText, content: str
) -> int:
    pieces = split_text(content, chunking.max_chars)
    name = sql.Identifier(schema_of_chunking(chunking.name))
    with connection.transaction():
        connection.execute(
            sql.SQL(
                "INSERT INTO {}.versions (thesis_id, version, chunks) VALUES (%s, %s, %s)"
            ).format(name),
            (text.thesis_id, text.version, len(pieces)),
        )
        with connection.cursor() as cursor:
            cursor.executemany(
                sql.SQL(
                    "INSERT INTO {}.chunks (thesis_id, version, source, position, language, text)"
                    " VALUES (%s, %s, %s, %s, %s, %s)"
                ).format(name),
                [
                    (
                        text.thesis_id,
                        text.version,
                        _BODY,
                        position,
                        detect_language(piece, chunking.languages),
                        piece,
                    )
                    for position, piece in enumerate(pieces)
                ],
            )
    _logger.debug("thesis %s %d has %d chunks", text.thesis_id, text.version, len(pieces))
    return len(pieces)
