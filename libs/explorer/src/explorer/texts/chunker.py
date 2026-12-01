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
from datetime import datetime

from psycopg import Connection, sql
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb

from explorer.db.connection import passing_failures
from explorer.domain import BodyText, ChunkId, ConfigurationError, ThesisId, Version, VersionKey
from explorer.texts.chunking import ChunkingConfig, split_text
from explorer.texts.storage import TextStorage

_logger = logging.getLogger(__name__)
_BODY = "body"
# The key of the settings in which a chunker that still detected the language of a chunk
# stored the candidate languages. The languages never shaped the chunks.
_OLD_LANGUAGES = "languages"


@dataclass(frozen=True, slots=True)
class StoredChunk:
    """A chunk of one version of a thesis as the schema of its chunking holds it."""

    chunk_id: ChunkId
    # Where the text comes from, `body` for the text of the thesis.
    source: str
    text: str


@dataclass(frozen=True, slots=True)
class ChunkedVersion:
    """The chunks of one version as one run of the chunker split it, in the order of the text.

    A version that the chunker deletes and splits again gets new chunk ids and a new
    `chunked_at` under the same number, for example after its text was locked and unlocked,
    which leaves the content of the record and so its version as they were.
    """

    chunked_at: datetime
    chunks: tuple[StoredChunk, ...]


def schema_of_chunking(name: str) -> str:
    """Return the name of the PostgreSQL schema of a chunking, such as `chunks_sentences_1000`."""
    return f"chunks_{name}"


def list_chunked_versions(
    connection: Connection[TupleRow], name: str
) -> dict[VersionKey, datetime]:
    """Return the versions that the chunking `name` has split, each with its `chunked_at`.

    Versions without chunks are included.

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
            sql.SQL("SELECT thesis_id, version, chunked_at FROM {}.versions").format(
                sql.Identifier(schema)
            )
        ).fetchall()
    return {
        (ThesisId(thesis_id), Version(version)): chunked_at
        for thesis_id, version, chunked_at in rows
    }


def read_version(
    connection: Connection[TupleRow], name: str, thesis_id: ThesisId, version: Version
) -> ChunkedVersion | None:
    """Return one version in the chunking `name`, or None when the chunking does not hold it.

    One query reads `chunked_at` and the chunks, so both come from the same split even while
    the chunker deletes the version or splits it again.
    """
    schema = sql.Identifier(schema_of_chunking(name))
    with passing_failures(connection, "cannot read the chunks of a version"):
        rows = connection.execute(
            sql.SQL(
                "SELECT v.chunked_at, c.id, c.source, c.text FROM {schema}.versions v"
                " LEFT JOIN {schema}.chunks c"
                " ON c.thesis_id = v.thesis_id AND c.version = v.version"
                " WHERE v.thesis_id = %s AND v.version = %s ORDER BY c.position"
            ).format(schema=schema),
            (thesis_id, version),
        ).fetchall()
    if not rows:
        return None
    chunks = tuple(
        StoredChunk(ChunkId(chunk_id), source, text)
        for _, chunk_id, source, text in rows
        if chunk_id is not None
    )
    return ChunkedVersion(rows[0][0], chunks)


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
    raises `ConfigurationError`, because its old chunks would mix with new ones. Only the
    key `languages`, which an older chunker stored, is dropped from the stored settings.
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
                " position integer NOT NULL, text text NOT NULL,"
                " FOREIGN KEY (thesis_id, version) REFERENCES {}.versions ON DELETE CASCADE,"
                " UNIQUE (thesis_id, version, source, position))"
            ).format(name, name)
        )
        # A schema made while the chunker still detected the language of a chunk has the
        # column `language`, which nothing reads. The drop runs only when the column is
        # there, because ALTER TABLE locks out every reader of the chunks, such as an export
        # that reads them in one long transaction.
        found = connection.execute(
            "SELECT 1 FROM information_schema.columns"
            " WHERE table_schema = %s AND table_name = 'chunks' AND column_name = 'language'",
            (schema_of_chunking(chunking.name),),
        ).fetchone()
        if found is not None:
            connection.execute(sql.SQL("ALTER TABLE {}.chunks DROP COLUMN language").format(name))
        stored = connection.execute(
            sql.SQL("SELECT chunking FROM {}.settings").format(name)
        ).fetchone()
        kept = None if stored is None else dict(stored[0])
        if kept is not None:
            kept.pop(_OLD_LANGUAGES, None)
            if kept != settings:
                raise ConfigurationError(
                    f"chunking {chunking.name} differs from its chunks, give it a new name"
                )
        if stored is None or stored[0] != settings:
            connection.execute(
                sql.SQL(
                    "INSERT INTO {}.settings (chunking) VALUES (%s)"
                    " ON CONFLICT (only_row) DO UPDATE SET chunking = excluded.chunking"
                ).format(name),
                (Jsonb(settings),),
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
                    "INSERT INTO {}.chunks (thesis_id, version, source, position, text)"
                    " VALUES (%s, %s, %s, %s, %s)"
                ).format(name),
                [
                    (text.thesis_id, text.version, _BODY, position, piece)
                    for position, piece in enumerate(pieces)
                ],
            )
    _logger.debug("thesis %s %d has %d chunks", text.thesis_id, text.version, len(pieces))
    return len(pieces)
