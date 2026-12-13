"""The index builder `index.dense.v1` and `DenseIndex`, which searches its builds by cosine.

A build keeps its entries in the schema that `schema_of_build` names, and only this module
writes and reads it:

- `entries` holds one row per chunk with its thesis, version, source and vector as
  `halfvec`. The run that writes the last entry of a new build creates the HNSW index for
  cosine distance, `entries_vector`, and the build gets its manifest only after that.
  Builds made before the index came last have had it from their start.
- `versions` holds the versions whose chunks are all in `entries`, each with the
  `chunked_at` of the split it took them from. A version that a stopped run added only in
  part has entries but no row here. A version that the chunker split again since has
  another `chunked_at`, so the builder removes it and adds it again.
- `state` holds one row: the vectors that the encoder gave the reference texts when the
  build started, and whether the entries changed since the last manifest. Every later run
  checks its encoder against those vectors, so one build never mixes the vectors of two
  encoders that `check_reference_outputs` tells apart.
"""

import logging
import socket
import time
from collections import Counter
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from psycopg import Connection, sql
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
from pydantic import ConfigDict, Field

from explorer.catalog.sync import find_latest_snapshot
from explorer.config import ConfigModel, validate
from explorer.db.connection import borrow_connection, passing_failures
from explorer.domain import ChunkId, ConfigurationError, ThesisId, Version, VersionKey
from explorer.indexes.builders import IndexChanges
from explorer.indexes.builds import (
    IndexBuild,
    Manifest,
    find_manifest,
    save_manifest,
    schema_of_build,
)
from explorer.models.embedding import EmbeddingProvider, EncoderSpec, Vector
from explorer.models.reference import (
    ReferenceOutputs,
    check_reference_outputs,
    compute_reference_outputs,
)
from explorer.registry import Factory, Need
from explorer.texts.chunker import StoredChunk, list_chunked_versions, read_version

_logger = logging.getLogger(__name__)
# A batch embeds chunks and writes them in one transaction, and a stop waits for the batch
# in progress. The size of the next batch follows the time of the last one, so that a batch
# takes about this many seconds on any device.
_BATCH_SECONDS = 5.0
_FIRST_BATCH = 16
_MAX_BATCH = 512
_VECTOR_INDEX = "entries_vector"

# A version whose chunks are all written, with the `chunked_at` of their split and their number.
type _Finished = tuple[VersionKey, datetime, int]


class EncoderTable(ConfigModel):
    """The table `[encoder]` of a dense index spec: an encoder in the registry and its params."""

    # The factory of the encoder checks the other keys, so they stay as they are here.
    model_config = ConfigDict(extra="allow")

    name: str = Field(min_length=1)

    @property
    def spec(self) -> EncoderSpec:
        """Return the encoder with the keys of the table other than `name` as its parameters."""
        return EncoderSpec(self.name, dict(self.model_extra or {}))


class DenseParams(ConfigModel):
    """The parameters of `index.dense.v1`: the keys of a spec other than `name` and `builder`."""

    # The chunking whose chunks the build embeds, by its name in `config/chunkings/`.
    chunking: str = Field(min_length=1)
    encoder: EncoderTable


class DenseBuilder:
    """A builder `index.dense.v1` with the parameters of one index spec."""

    def __init__(self, params: DenseParams) -> None:
        self._params = params

    @property
    def encoder(self) -> EncoderSpec:
        return self._params.encoder.spec

    def find_changes(self, connection: Connection[TupleRow], build_id: int) -> IndexChanges:
        snapshot = find_latest_snapshot(connection)
        chunked = list_chunked_versions(connection, self._params.chunking)
        schema = sql.Identifier(schema_of_build(build_id))
        complete: dict[VersionKey, datetime] = {}
        started: set[VersionKey] = set()
        with passing_failures(connection, "cannot read an index build"):
            if _has_tables(connection, build_id):
                complete = {
                    (ThesisId(thesis_id), Version(version)): chunked_at
                    for thesis_id, version, chunked_at in connection.execute(
                        sql.SQL("SELECT thesis_id, version, chunked_at FROM {}.versions").format(
                            schema
                        )
                    ).fetchall()
                }
                started = {
                    (ThesisId(thesis_id), Version(version))
                    for thesis_id, version in connection.execute(
                        sql.SQL("SELECT DISTINCT thesis_id, version FROM {}.entries").format(schema)
                    ).fetchall()
                }
        split_again = {key for key, at in complete.items() if key in chunked and chunked[key] != at}
        return IndexChanges(
            add=tuple(sorted(key for key, at in chunked.items() if complete.get(key) != at)),
            remove=tuple(sorted(((complete.keys() | started) - chunked.keys()) | split_again)),
            snapshot=snapshot,
        )

    def build(
        self,
        connection: Connection[TupleRow],
        build_id: int,
        changes: IndexChanges,
        encoder: EmbeddingProvider | None,
        stopping: Callable[[], bool],
        counts: Counter[str],
        *,
        vectors_from: str | None = None,
    ) -> bool:
        if encoder is None:
            raise ValueError("index.dense.v1 needs an encoder of its chunks")
        reference = _prepare_build(connection, build_id, encoder)
        for key in changes.remove:
            if stopping():
                return False
            _delete_version(connection, build_id, key)
            counts["versions_removed"] += 1
        if not self._add(connection, build_id, changes.add, encoder, stopping, counts):
            return False
        # On the computer of the maintainer, the 963,758 chunks of v1 copied into a new table
        # went in at 3,253 a second without the graph and at 236 a second into it, and the
        # index over all of them took 188 s. So a new build creates the index once, after its
        # last entry.
        if not _has_vector_index(connection, build_id):
            if stopping():
                return False
            _create_vector_index(connection, build_id)
            counts["vector_indexes_created"] += 1
        if changes.snapshot is not None:
            _save_manifest(connection, build_id, changes.snapshot, reference, vectors_from)
        return True

    def _add(
        self,
        connection: Connection[TupleRow],
        build_id: int,
        versions: Sequence[VersionKey],
        encoder: EmbeddingProvider,
        stopping: Callable[[], bool],
        counts: Counter[str],
    ) -> bool:
        size = _FIRST_BATCH
        batch: list[tuple[VersionKey, StoredChunk]] = []
        # Versions whose chunks are all in `batch` or in `entries`. The next write records
        # them in `versions`, after their last entries or together with them.
        finished: list[_Finished] = []
        for key in versions:
            version = read_version(connection, self._params.chunking, *key)
            if version is None:
                # The chunker deleted the version since `find_changes`, the next run removes it.
                continue
            embedded = _embedded_chunks(connection, build_id, key)
            # Entries of a stopped run from a split that the chunker has replaced since.
            if gone := embedded - {chunk.chunk_id for chunk in version.chunks}:
                _delete_entries(connection, build_id, gone)
            for chunk in version.chunks:
                if chunk.chunk_id in embedded:
                    continue
                batch.append((key, chunk))
                if len(batch) >= size:
                    if stopping():
                        return False
                    size = _write_batch(connection, build_id, encoder, batch, finished, size)
                    counts["chunks_embedded"] += len(batch)
                    counts["versions_added"] += len(finished)
                    batch, finished = [], []
            finished.append((key, version.chunked_at, len(version.chunks)))
            # Counted with the chunks, so that a long row of versions without missing chunks
            # still reaches `stopping` between writes.
            if len(batch) + len(finished) >= size:
                if stopping():
                    return False
                size = _write_batch(connection, build_id, encoder, batch, finished, size)
                counts["chunks_embedded"] += len(batch)
                counts["versions_added"] += len(finished)
                batch, finished = [], []
        if batch or finished:
            if stopping():
                return False
            _write_batch(connection, build_id, encoder, batch, finished, size)
            counts["chunks_embedded"] += len(batch)
            counts["versions_added"] += len(finished)
        return True


@dataclass(frozen=True, slots=True)
class NearestChunk:
    """A chunk that `DenseIndex.find_nearest` found, with the cosine of its vector and the query."""

    chunk_id: ChunkId
    thesis_id: ThesisId
    version: Version
    # Where the text of the chunk comes from, `body` for the text of the thesis.
    source: str
    score: float


class DenseIndex:
    """The entries of one finished dense build, which search compares with query vectors.

    `find_nearest` borrows a connection of the pool for each query, so threads of the API
    can call one instance at once.
    """

    def __init__(
        self,
        pool: ConnectionPool[Connection[TupleRow]],
        build_id: int,
        manifest: Manifest,
        encoder: EncoderSpec,
        *,
        exact: bool = False,
    ) -> None:
        if manifest.reference_outputs is None:
            raise ConfigurationError(f"the manifest of index build {build_id} has no vectors")
        self._pool = pool
        self._build_id = build_id
        self._manifest = manifest
        self._reference_outputs = manifest.reference_outputs
        self._encoder = encoder
        self._exact = exact

    @property
    def index_build(self) -> IndexBuild:
        return IndexBuild(self._build_id, self._manifest.revision)

    @property
    def encoder(self) -> EncoderSpec:
        """Return the encoder that embedded the chunks, which has to embed the query too."""
        return self._encoder

    @property
    def reference_outputs(self) -> ReferenceOutputs:
        """Return the vectors that the encoder gave the reference texts when the build started.

        The encoder that embeds queries for this index has to pass `check_reference_outputs`
        against them.
        """
        return self._reference_outputs

    def find_nearest(
        self, vector: Vector, count: int, ef_search: int | None = None
    ) -> tuple[NearestChunk, ...]:
        """Return at most `count` chunks whose vectors have the highest cosine with `vector`.

        The best come first, and of chunks with an equal score the lower chunk id. The HNSW
        index finds them without comparing every entry, so a chunk can be missing that an
        exact search would return. A longer candidate list `ef_search` misses fewer, and
        `choose_ef_search` gives its length. An index created with `exact` compares every
        entry and ignores `ef_search`. It returns the same chunks on every run, even where
        scores tie at the last place.
        """
        schema = sql.Identifier(schema_of_build(self._build_id))
        query = _as_text(vector)
        with (
            borrow_connection(self._pool, "cannot search an index build") as connection,
            connection.transaction(),
        ):
            if self._exact:
                # Without an index scan PostgreSQL compares the query with every entry. The
                # chunk id decides between equal distances, which HNSW could not sort by.
                connection.execute("SET LOCAL enable_indexscan = off")
                order = sql.SQL("ORDER BY vector <=> %s::halfvec, chunk_id")
            else:
                # One pass of HNSW finds at most `hnsw.ef_search` entries. The iterative scan
                # goes on past them until the request is full, up to `hnsw.max_scan_tuples`
                # entries that it visits, 20,000 by default.
                connection.execute(
                    "SELECT set_config('hnsw.iterative_scan', 'strict_order', true),"
                    " set_config('hnsw.ef_search', %s, true)",
                    (str(choose_ef_search(count, ef_search)),),
                )
                order = sql.SQL("ORDER BY vector <=> %s::halfvec")
            rows = connection.execute(
                sql.SQL(
                    "SELECT chunk_id, thesis_id, version, source, 1 - (vector <=> %s::halfvec)"
                    " FROM {schema}.entries {order} LIMIT %s"
                ).format(schema=schema, order=order),
                (query, query, count),
            ).fetchall()
        found = [
            NearestChunk(ChunkId(chunk_id), ThesisId(thesis_id), Version(version), source, score)
            for chunk_id, thesis_id, version, source, score in rows
        ]
        # HNSW orders by the distances of its own normalized copies of the vectors, which
        # can differ from the score in the last digits.
        return tuple(sorted(found, key=lambda chunk: (-chunk.score, chunk.chunk_id)))


def choose_ef_search(count: int, ef_search: int | None) -> int:
    """Return the length of the HNSW candidate list for a request of `count` chunks.

    A given `ef_search` wins. Without it the list is as long as the request, so that one
    pass finds the whole request, but at least 40, the default of pgvector, and at most
    1000, its limit.
    """
    return min(max(count, 40), 1000) if ef_search is None else ef_search


FACTORY = Factory(
    params_model=DenseParams,
    build=DenseBuilder,
    contract_params=DenseParams(
        chunking="corpus",
        encoder=EncoderTable.model_validate({"name": "embed.fake-hash.v1", "dimension": 16}),
    ),
    needs=frozenset({Need.DB}),
)


def _has_tables(connection: Connection[TupleRow], build_id: int) -> bool:
    found = connection.execute(
        "SELECT 1 FROM pg_tables WHERE schemaname = %s AND tablename = 'versions'",
        (schema_of_build(build_id),),
    ).fetchone()
    return found is not None


def _prepare_build(
    connection: Connection[TupleRow], build_id: int, encoder: EmbeddingProvider
) -> ReferenceOutputs:
    schema = sql.Identifier(schema_of_build(build_id))
    with passing_failures(connection, "cannot prepare an index build"), connection.transaction():
        for statement in (
            "CREATE SCHEMA IF NOT EXISTS {schema}",
            "CREATE TABLE IF NOT EXISTS {schema}.state ("
            " only_row boolean PRIMARY KEY DEFAULT true CHECK (only_row),"
            " reference_outputs jsonb NOT NULL,"
            " unsaved_changes boolean NOT NULL DEFAULT false)",
            "CREATE TABLE IF NOT EXISTS {schema}.versions ("
            " thesis_id text NOT NULL, version integer NOT NULL,"
            " chunked_at timestamptz NOT NULL, chunks integer NOT NULL,"
            " PRIMARY KEY (thesis_id, version))",
            "CREATE TABLE IF NOT EXISTS {schema}.entries ("
            " chunk_id bigint PRIMARY KEY, thesis_id text NOT NULL, version integer NOT NULL,"
            " source text NOT NULL, vector halfvec({dimension}) NOT NULL)",
            "CREATE INDEX IF NOT EXISTS entries_version ON {schema}.entries (thesis_id, version)",
        ):
            connection.execute(
                sql.SQL(statement).format(schema=schema, dimension=sql.Literal(encoder.dimension))
            )
        stored = connection.execute(
            sql.SQL("SELECT reference_outputs FROM {}.state").format(schema)
        ).fetchone()
        if stored is None:
            reference = compute_reference_outputs(encoder)
            connection.execute(
                sql.SQL("INSERT INTO {}.state (reference_outputs) VALUES (%s)").format(schema),
                (Jsonb(reference.model_dump(mode="json")),),
            )
            return reference
    source = f"index build {build_id}"
    reference = validate(ReferenceOutputs, stored[0], source)
    check_reference_outputs(encoder, reference, source)
    return reference


def _has_vector_index(connection: Connection[TupleRow], build_id: int) -> bool:
    with passing_failures(connection, "cannot read an index build"):
        found = connection.execute(
            "SELECT 1 FROM pg_indexes WHERE schemaname = %s AND indexname = %s",
            (schema_of_build(build_id), _VECTOR_INDEX),
        ).fetchone()
    return found is not None


def _create_vector_index(connection: Connection[TupleRow], build_id: int) -> None:
    started = time.monotonic()
    with (
        passing_failures(connection, "cannot create the vector index of an index build"),
        connection.transaction(),
    ):
        # The limit of the deployment suits a query of the API, and the graph of a whole
        # build takes far longer. A cancel would end every run at the same place.
        connection.execute("SET LOCAL statement_timeout = 0")
        connection.execute(
            sql.SQL(
                "CREATE INDEX {index} ON {schema}.entries USING hnsw (vector halfvec_cosine_ops)"
            ).format(
                index=sql.Identifier(_VECTOR_INDEX),
                schema=sql.Identifier(schema_of_build(build_id)),
            )
        )
    elapsed = time.monotonic() - started
    _logger.info("index build %d: vector index created in %.0f s", build_id, elapsed)


def _delete_version(connection: Connection[TupleRow], build_id: int, key: VersionKey) -> None:
    schema = sql.Identifier(schema_of_build(build_id))
    with (
        passing_failures(connection, "cannot delete from an index build"),
        connection.transaction(),
    ):
        deleted = connection.execute(
            sql.SQL("DELETE FROM {}.entries WHERE thesis_id = %s AND version = %s").format(schema),
            key,
        ).rowcount
        connection.execute(
            sql.SQL("DELETE FROM {}.versions WHERE thesis_id = %s AND version = %s").format(schema),
            key,
        )
        if deleted:
            _mark_changed(connection, build_id)
    _logger.debug("deleted %s %d from index build %d", *key, build_id)


def _delete_entries(
    connection: Connection[TupleRow], build_id: int, chunk_ids: Collection[ChunkId]
) -> None:
    with (
        passing_failures(connection, "cannot delete from an index build"),
        connection.transaction(),
    ):
        connection.execute(
            sql.SQL("DELETE FROM {}.entries WHERE chunk_id = ANY(%s)").format(
                sql.Identifier(schema_of_build(build_id))
            ),
            (list(chunk_ids),),
        )
        _mark_changed(connection, build_id)


def _embedded_chunks(
    connection: Connection[TupleRow], build_id: int, key: VersionKey
) -> set[ChunkId]:
    with passing_failures(connection, "cannot read an index build"):
        rows = connection.execute(
            sql.SQL("SELECT chunk_id FROM {}.entries WHERE thesis_id = %s AND version = %s").format(
                sql.Identifier(schema_of_build(build_id))
            ),
            key,
        ).fetchall()
    return {ChunkId(chunk_id) for (chunk_id,) in rows}


def _write_batch(
    connection: Connection[TupleRow],
    build_id: int,
    encoder: EmbeddingProvider,
    batch: Sequence[tuple[VersionKey, StoredChunk]],
    finished: Sequence[_Finished],
    size: int,
) -> int:
    started = time.monotonic()
    entries: list[tuple[ChunkId, ThesisId, Version, str, str]] = []
    if batch:
        vectors = encoder.embed_chunks([chunk.text for _, chunk in batch])
        entries = [
            (chunk.chunk_id, thesis_id, version, chunk.source, _as_text(vector))
            for ((thesis_id, version), chunk), vector in zip(batch, vectors, strict=True)
        ]
    schema = sql.Identifier(schema_of_build(build_id))
    with (
        passing_failures(connection, "cannot write to an index build"),
        connection.transaction(),
        connection.cursor() as cursor,
    ):
        cursor.executemany(
            sql.SQL(
                "INSERT INTO {}.entries (chunk_id, thesis_id, version, source, vector)"
                " VALUES (%s, %s, %s, %s, %s::halfvec)"
            ).format(schema),
            entries,
        )
        cursor.executemany(
            sql.SQL(
                "INSERT INTO {}.versions (thesis_id, version, chunked_at, chunks)"
                " VALUES (%s, %s, %s, %s)"
            ).format(schema),
            [(thesis_id, version, at, chunks) for (thesis_id, version), at, chunks in finished],
        )
        if entries:
            _mark_changed(connection, build_id)
    elapsed = time.monotonic() - started
    _logger.debug("index build %d: %d chunks in %.1f s", build_id, len(batch), elapsed)
    # At most twice as large, so that one quick batch of short chunks does not lead to
    # a batch of long ones that takes far longer.
    wanted = int(size * _BATCH_SECONDS / max(elapsed, 0.001))
    return max(1, min(_MAX_BATCH, 2 * size, wanted))


def _mark_changed(connection: Connection[TupleRow], build_id: int) -> None:
    connection.execute(
        sql.SQL("UPDATE {}.state SET unsaved_changes = true").format(
            sql.Identifier(schema_of_build(build_id))
        )
    )


def _save_manifest(
    connection: Connection[TupleRow],
    build_id: int,
    snapshot: int,
    reference: ReferenceOutputs,
    vectors_from: str | None,
) -> None:
    schema = sql.Identifier(schema_of_build(build_id))
    with (
        passing_failures(connection, "cannot save the manifest of an index build"),
        connection.transaction(),
    ):
        row = connection.execute(
            sql.SQL(
                "SELECT (SELECT count(*) FROM {schema}.entries),"
                " (SELECT count(DISTINCT thesis_id) FROM {schema}.entries),"
                " (SELECT unsaved_changes FROM {schema}.state)"
            ).format(schema=schema)
        ).fetchone()
        if row is None:
            raise AssertionError("SELECT of the state of a build returned no row")
        chunks, theses, changed = row
        previous = find_manifest(connection, build_id)
        if vectors_from is None and previous is not None:
            vectors_from = previous.vectors_from
        manifest = Manifest(
            revision=1 if previous is None else previous.revision + int(changed),
            snapshot=snapshot,
            chunks=chunks,
            theses=theses,
            host=socket.gethostname(),
            finished_at=datetime.now(UTC),
            reference_outputs=reference,
            vectors_from=vectors_from,
        )
        save_manifest(connection, build_id, manifest)
        connection.execute(sql.SQL("UPDATE {}.state SET unsaved_changes = false").format(schema))
    _logger.info("index build %d at revision %d", build_id, manifest.revision)


def _as_text(vector: Vector) -> str:
    # pgvector reads a vector as text in brackets, which needs no adapter in psycopg.
    return "[" + ",".join(str(value) for value in vector.tolist()) + "]"
