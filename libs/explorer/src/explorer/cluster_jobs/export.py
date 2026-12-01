"""`explorer-batch embed export` calls `export_chunks`, which writes the input of an embedding job.

The input is the chunks of one chunking for the theses in scope, in the shards of
`explorer.cluster_jobs.shards`. Every shard ends with the reference texts, so every shard
comes back with the reference outputs of the GPU that embedded it. The
export writes into `in.partial/` of the run folder and renames it to `in/` at the end, so
a folder `in/` always holds a whole export.
"""

import logging
import shutil
from collections import Counter
from collections.abc import Callable, Collection
from datetime import UTC, datetime
from pathlib import Path

from psycopg import Connection
from psycopg.rows import TupleRow

from explorer.catalog.sync import find_latest_snapshot
from explorer.cluster_jobs.shards import (
    INPUT,
    ExportManifest,
    ShardFile,
    ShardText,
    hash_text,
    shard_name,
    write_export_manifest,
    write_shard,
)
from explorer.config import validate
from explorer.db.connection import passing_failures
from explorer.domain import ConfigurationError, ThesisId
from explorer.indexes.dense import DenseParams
from explorer.indexes.specs import IndexSpec
from explorer.models.reference import REFERENCE_TEXTS
from explorer.texts.chunker import list_chunked_versions, read_version

_logger = logging.getLogger(__name__)

_PARTIAL = f"{INPUT}.partial"
_REFERENCE = tuple(
    ShardText(chunk_id=None, kind=kind, text_hash=hash_text(text), text=text)
    for kind, text in REFERENCE_TEXTS
)


def export_chunks(
    connection: Connection[TupleRow],
    spec: IndexSpec,
    scope: Collection[ThesisId] | None,
    run_folder: Path,
    shard_size: int,
    stopping: Callable[[], bool],
    counts: Counter[str],
) -> bool:
    """Write the chunks of the dense `spec` into shards in `run_folder/in` and return True.

    Each shard holds `shard_size` chunks, the last one may hold fewer, and then the
    reference texts. The chunks follow the theses by id and each text from its start. With
    `scope` None it exports the chunks of every thesis. The chunks and the snapshot come
    from one moment of the database, even when the chunker runs at the same time. When
    `stopping` ends the export early, it returns False and leaves no `in/`, so the next run
    exports everything again.

    Raises:
        ConfigurationError: `run_folder/in` exists already, `spec` has no parameters of
            a dense index, the catalog has no snapshot yet, the chunker never ran for the
            chunking, or it has no chunks in `scope`.
        Unavailable: The connection to the database broke off.
    """
    if shard_size < 1:
        raise ValueError(f"a shard holds at least one chunk, not {shard_size}")
    target = run_folder / INPUT
    if target.exists():
        raise ConfigurationError(f"{target} exists already, export into a new run folder")
    partial = run_folder / _PARTIAL
    # Left by an export whose process was killed.
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    try:
        manifest = _write_shards(connection, spec, scope, partial, shard_size, stopping)
        if manifest is None:
            return False
        write_export_manifest(partial, manifest)
        partial.replace(target)
    finally:
        shutil.rmtree(partial, ignore_errors=True)
    counts["chunks"] += manifest.chunks
    counts["theses"] += manifest.theses
    counts["shards"] += len(manifest.shards)
    return True


def _write_shards(
    connection: Connection[TupleRow],
    spec: IndexSpec,
    scope: Collection[ThesisId] | None,
    folder: Path,
    shard_size: int,
    stopping: Callable[[], bool],
) -> ExportManifest | None:
    params = validate(DenseParams, spec.params, f"index spec {spec.name}")
    chunking = params.chunking
    shards: list[ShardFile] = []
    pending: list[ShardText] = []
    chunks = 0
    theses: set[ThesisId] = set()

    def write_pending() -> None:
        shards.append(write_shard(folder / shard_name(len(shards)), [*pending, *_REFERENCE]))
        pending.clear()

    with passing_failures(connection, "cannot export the chunks"), connection.transaction():
        # Every query of the transaction sees the database as the first one saw it, so
        # a run of the chunker at the same time changes nothing that the export reads.
        connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        snapshot = find_latest_snapshot(connection)
        if snapshot is None:
            raise ConfigurationError("the catalog has no snapshot yet, run explorer-batch sync")
        versions = sorted(
            key
            for key in list_chunked_versions(connection, chunking)
            if scope is None or key[0] in scope
        )
        for thesis_id, version in versions:
            if stopping():
                return None
            chunked = read_version(connection, chunking, thesis_id, version)
            # The transaction still sees every version that it listed, so None never comes.
            for chunk in chunked.chunks if chunked is not None else ():
                pending.append(
                    ShardText(
                        chunk_id=chunk.chunk_id,
                        kind="chunk",
                        text_hash=hash_text(chunk.text),
                        text=chunk.text,
                    )
                )
                chunks += 1
                theses.add(thesis_id)
                if len(pending) == shard_size:
                    write_pending()
    if pending:
        write_pending()
    if not shards:
        raise ConfigurationError(f"chunking {chunking} has no chunks in the scope")
    _logger.info("exported %d chunks of %d theses into %d shards", chunks, len(theses), len(shards))
    return ExportManifest(
        spec=spec,
        chunking=chunking,
        snapshot=snapshot,
        encoder=params.encoder.spec,
        chunks=chunks,
        theses=len(theses),
        shards=tuple(shards),
        exported_at=datetime.now(UTC),
    )
