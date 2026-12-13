"""The chunks of the stored texts and of the metadata in PostgreSQL, one schema per chunking.

The schema of a chunking, `chunks_<name>`, has the tables `settings`, `versions` and
`chunks`. Only this module writes it, and the index builds read the chunks from it.
`chunk_texts` makes the schema hold the chunks of exactly the texts that the catalog lists,
and `chunk_metadata` of exactly the versions that it lists: each deletes the chunks of
a version that the list no longer names and chunks a listed version that has no chunks yet.
The chunks of one version are written in one transaction, so a stopped run leaves no
version split in half.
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
from explorer.domain import (
    BodyText,
    ChunkId,
    ConfigurationError,
    MetadataValue,
    ThesisId,
    Version,
    VersionKey,
)
from explorer.texts.chunking import ChunkingConfig, split_text
from explorer.texts.metadata import build_metadata_chunks
from explorer.texts.storage import TextStorage

_logger = logging.getLogger(__name__)
# Older chunkers detected the language of each chunk and stored the candidate languages under
# this key of the settings. The languages never changed the split, so their chunks stay valid.
_OLD_LANGUAGES = "languages"


@dataclass(frozen=True, slots=True)
class StoredChunk:
    """One chunk of a thesis version, as `read_version` returns it."""

    chunk_id: ChunkId
    # Where the text of the chunk comes from: `body` for the text of the thesis, `metadata`
    # for its titles, keywords and abstract.
    source: str
    text: str


@dataclass(frozen=True, slots=True)
class ChunkedVersion:
    """The chunks of one thesis version from one run of the chunker, in the order of the text.

    The chunker can delete a version and split it again under the same number, for example
    when its text was locked and released again: the catalog leaves the fields of access out
    of the content of a version, so the number stays. The new chunks get new ids and a new
    `chunked_at`, and an index build that finds another `chunked_at` than it stored replaces
    the entries of that version.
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

    A version whose text gave no chunks is included too.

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
    raises `ConfigurationError`, because its old chunks would mix with new ones. The
    comparison leaves out the key `languages`, which older chunkers stored, and the run
    removes that key from the stored settings. `counts` gets the keys `versions_deleted`,
    `versions_chunked` and `chunks`.

    Raises:
        ValueError: The chunking makes its chunks of the metadata, not of the body.
    """
    max_chars = chunking.max_chars
    if chunking.source != "body" or max_chars is None:
        raise ValueError(f"chunking {chunking.name} does not split the body")

    def split(key: VersionKey) -> list[str] | None:
        content = storage.read(*key)
        # None: not extracted yet, or deleted by a run of extract at the same time.
        return None if content is None else split_text(content, max_chars)

    listed = None if texts is None else {(text.thesis_id, text.version) for text in texts}
    return _match_versions(connection, chunking, listed, split, stopping, counts)


def chunk_metadata(
    connection: Connection[TupleRow],
    chunking: ChunkingConfig,
    versions: Sequence[VersionKey] | None,
    read_metadata: Callable[[ThesisId, Version], Sequence[MetadataValue] | None],
    stopping: Callable[[], bool],
    counts: Counter[str],
) -> bool:
    """Make the metadata chunks of `chunking` match the listed versions, False if stopped early.

    `versions` is the list from `explorer.catalog.texts.list_metadata_versions`, and
    `read_metadata` reads the metadata of one version from the catalog. A version gets the
    chunks of `explorer.texts.metadata.build_metadata_chunks`, and a version that
    `read_metadata` does not find gets none yet. A version keeps its metadata while it keeps
    its number, so its chunks never change, and a corrected thesis gets the chunks of its new
    version. Otherwise the run works as `chunk_texts`: with None it chunks and deletes
    nothing, a changed chunking raises `ConfigurationError`, and `counts` gets the same keys.

    Raises:
        ValueError: The chunking splits the body, not the metadata.
    """
    if chunking.source != "metadata":
        raise ValueError(f"chunking {chunking.name} does not chunk the metadata")

    def build(key: VersionKey) -> list[str] | None:
        metadata = read_metadata(*key)
        return None if metadata is None else build_metadata_chunks(metadata)

    listed = None if versions is None else set(versions)
    return _match_versions(connection, chunking, listed, build, stopping, counts)


def _match_versions(
    connection: Connection[TupleRow],
    chunking: ChunkingConfig,
    listed: set[VersionKey] | None,
    build: Callable[[VersionKey], Sequence[str] | None],
    stopping: Callable[[], bool],
    counts: Counter[str],
) -> bool:
    with passing_failures(connection, "the chunker lost the database"):
        _create_or_check_schema(connection, chunking)
        if listed is None:
            _logger.warning(
                "the catalog names no versions to keep, chunking %s chunks and deletes nothing",
                chunking.name,
            )
            return True
        rows = connection.execute(
            sql.SQL("SELECT thesis_id, version FROM {}.versions").format(
                sql.Identifier(schema_of_chunking(chunking.name))
            )
        ).fetchall()
        chunked = {(ThesisId(thesis_id), Version(version)) for thesis_id, version in rows}
        for thesis_id, version in sorted(chunked - listed):
            if stopping():
                return False
            _delete_version(connection, chunking, thesis_id, version)
            counts["versions_deleted"] += 1
        for key in sorted(listed - chunked):
            if stopping():
                return False
            pieces = build(key)
            # Nothing to chunk now, such as a text that is not extracted yet: the version stays
            # without chunks and the next run tries it again.
            if pieces is None:
                continue
            counts["chunks"] += _write_version(connection, chunking, key, pieces)
            counts["versions_chunked"] += 1
    return True


def _create_or_check_schema(connection: Connection[TupleRow], chunking: ChunkingConfig) -> None:
    name = sql.Identifier(schema_of_chunking(chunking.name))
    # A chunking of the body leaves `source` out, so it stores the same settings as before the
    # key existed and its schema stays valid.
    left_out = {"source"} if chunking.source == "body" else set[str]()
    settings = chunking.model_dump(mode="json", exclude=left_out)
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
                " source text NOT NULL CHECK (source IN ('body', 'metadata')),"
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


def _write_version(
    connection: Connection[TupleRow],
    chunking: ChunkingConfig,
    key: VersionKey,
    pieces: Sequence[str],
) -> int:
    thesis_id, version = key
    name = sql.Identifier(schema_of_chunking(chunking.name))
    with connection.transaction():
        connection.execute(
            sql.SQL(
                "INSERT INTO {}.versions (thesis_id, version, chunks) VALUES (%s, %s, %s)"
            ).format(name),
            (thesis_id, version, len(pieces)),
        )
        with connection.cursor() as cursor:
            cursor.executemany(
                sql.SQL(
                    "INSERT INTO {}.chunks (thesis_id, version, source, position, text)"
                    " VALUES (%s, %s, %s, %s, %s)"
                ).format(name),
                [
                    (thesis_id, version, chunking.source, position, piece)
                    for position, piece in enumerate(pieces)
                ],
            )
    _logger.debug("thesis %s %d has %d chunks", thesis_id, version, len(pieces))
    return len(pieces)
