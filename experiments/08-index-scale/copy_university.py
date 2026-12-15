"""Copy the vectors of the whole university, or of a sample of it, from the cluster into bench-db.

The cluster embedded every chunk of the chunking sentences_1000 of the whole university, the
shards of a run folder: the export in `in/` and the vectors of each shard in `out/`. The
script reads them with explorer.cluster_jobs as the import of the application does: every
shard of the manifest of the export must have its vectors, of that export and encoder and
with their SHA-256, and each vector gets norm 1 again. The rows without a chunk id hold the
reference texts of the model and stay out. The database of config/deployment/full.toml
tells the thesis and version of each chunk. The script writes them into the table `entries`
of the database of the corpus in bench-db, with the index on the thesis and version of an
index build, but no index of vectors: each variant creates its own.

A sample holds every target of the queries of the corpus, then whole theses in the order of
the SHA-256 of their id, until it has as many chunks as the corpus names. Each query thus
looks for its target among the chunks of random other theses, and every run picks the same
theses. Once the table exists, the script copies nothing and only refreshes its statistics,
and `DROP DATABASE` in bench-db starts over.

Usage, from the root of the repository, with the password of the database of full.toml and
<run> the run folder of the cluster:
    EXPLORER_DATABASE_PASSWORD=... uv run python experiments/08-index-scale/copy_university.py
        --corpus university-3m --run <run>
"""

from __future__ import annotations

import argparse
import hashlib
import struct
import time
from array import array
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from common import (
    BENCH_PASSWORD,
    CORPORA,
    DIMENSION,
    Corpus,
    ThesisNumbers,
    bench_database,
    connect_bench,
    connect_university,
    create_entries,
    has_entries,
    index_entries,
    read_queries,
)
from numpy.typing import NDArray
from psycopg import Connection, sql
from psycopg.rows import TupleRow

from explorer.cluster_jobs.shards import (
    INPUT,
    OUTPUT,
    find_shard_vectors,
    read_export_manifest,
    read_shard_vectors,
)
from explorer.db.connection import connect
from explorer.texts.chunker import schema_of_chunking

COLUMNS = "chunk_id, thesis_id, version, source, vector"
# The start and the end of the binary format of COPY, as the documentation of PostgreSQL
# gives them: a signature, the flags and the length of a header extension, then -1 fields.
COPY_HEADER = b"PGCOPY\n\xff\r\n\x00" + struct.pack(">ii", 0, 0)
COPY_TRAILER = struct.pack(">h", -1)
# The chunking sentences_1000 cuts the body of a thesis only.
SOURCE_FIELD = struct.pack(">i", 4) + b"body"


@dataclass(frozen=True, slots=True)
class Shard:
    """The number of a shard, and the row of its vectors and the id of each chunk in it."""

    number: int
    positions: NDArray[np.intp]
    chunk_ids: NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class Chunks:
    """The thesis and the version of every chunk of sentences_1000, by chunk id."""

    ids: NDArray[np.int64]
    thesis_numbers: NDArray[np.int32]
    versions: NDArray[np.int32]
    theses: Sequence[str]

    def find_rows(self, chunk_ids: NDArray[np.int64]) -> NDArray[np.intp]:
        """Return the row of each of `chunk_ids`, which must all be known."""
        rows = np.minimum(np.searchsorted(self.ids, chunk_ids), len(self.ids) - 1)
        if not np.array_equal(self.ids[rows], chunk_ids):
            raise ValueError("a shard holds a chunk that the database does not know")
        return rows


def read_shards(run: Path) -> list[Shard]:
    """Return every shard of the export in the run folder `run`, in the order of the export."""
    manifest = read_export_manifest(run / INPUT)
    shards: list[Shard] = []
    for number, shard in enumerate(manifest.shards):
        found = find_shard_vectors(run / OUTPUT, number)
        if found is None:
            raise ValueError(f"shard {number} has no vectors")
        if (found.shard_sha256, found.encoder) != (shard.sha256, manifest.encoder):
            raise ValueError(f"the vectors of shard {number} are of another export or encoder")
        positions = [position for position, key in enumerate(found.keys) if key[0] is not None]
        if any(found.keys[position][1] != "chunk" for position in positions):
            raise ValueError(f"shard {number} holds an id of something other than a chunk")
        chunk_ids = np.array([found.keys[position][0] for position in positions], dtype=np.int64)
        shards.append(Shard(number, np.array(positions, dtype=np.intp), chunk_ids))
    if sum(len(shard.chunk_ids) for shard in shards) != manifest.chunks:
        raise ValueError(f"the shards do not hold the {manifest.chunks} chunks of the export")
    return shards


def read_chunks(university: Connection[TupleRow]) -> Chunks:
    ids = array("q")
    numbers = array("i")
    versions = array("i")
    theses = ThesisNumbers()
    statement = sql.SQL("SELECT id, thesis_id, version FROM {}.chunks ORDER BY id").format(
        sql.Identifier(schema_of_chunking("sentences_1000"))
    )
    with university.transaction(), university.cursor(name="chunks") as cursor:
        # The deployment allows a statement 30 s, and 30 million rows take minutes.
        university.execute("SET LOCAL statement_timeout = 0")
        cursor.itersize = 100_000
        cursor.execute(statement)
        for chunk_id, thesis_id, version in cursor:
            ids.append(chunk_id)
            numbers.append(theses.number(thesis_id))
            versions.append(version)
    return Chunks(
        np.frombuffer(ids, dtype=np.int64),
        np.frombuffer(numbers, dtype=np.int32),
        np.frombuffer(versions, dtype=np.int32),
        theses.theses,
    )


def choose_theses(
    chunks_per_thesis: Mapping[str, int], targets: Iterable[str], limit: int | None
) -> set[str]:
    """Return theses that hold at least `limit` chunks together, or all theses for None.

    The targets come first, those without chunks left out, then other theses in the order of
    the SHA-256 of their id.
    """
    if limit is None:
        return set(chunks_per_thesis)
    chosen = {thesis for thesis in targets if thesis in chunks_per_thesis}
    count = sum(chunks_per_thesis[thesis] for thesis in chosen)
    by_hash = sorted(chunks_per_thesis, key=lambda thesis: hashlib.sha256(thesis.encode()).digest())
    for thesis in by_hash:
        if count >= limit:
            break
        if thesis not in chosen:
            chosen.add(thesis)
            count += chunks_per_thesis[thesis]
    return chosen


def encode_rows(
    chunk_ids: NDArray[np.int64],
    thesis_ids: Sequence[str],
    versions: NDArray[np.int32],
    vectors: NDArray[np.float32],
) -> bytes:
    """Return rows of `entries` in the binary format of COPY, without its header and end.

    Each row is the count of its fields, then each field as its length and its bytes,
    big-endian. A halfvec is its dimension and an unused int16, then its values in float16,
    the form that common._HalfvecLoader reads.
    """
    vector_header = struct.pack(">ihh", 4 + 2 * DIMENSION, DIMENSION, 0)
    values = vectors.astype(">f2")
    parts: list[bytes] = []
    for chunk_id, thesis_id, version, vector in zip(
        chunk_ids.tolist(), thesis_ids, versions.tolist(), values, strict=True
    ):
        thesis = thesis_id.encode()
        parts.append(
            struct.pack(">hiq", 5, 8, chunk_id)
            + struct.pack(">i", len(thesis))
            + thesis
            + struct.pack(">ii", 4, version)
            + SOURCE_FIELD
            + vector_header
            + vector.tobytes()
        )
    return b"".join(parts)


def copy_entries(
    bench: Connection[TupleRow],
    run: Path,
    shards: Sequence[Shard],
    chunks: Chunks,
    chosen: NDArray[np.bool_],
) -> int:
    """Create `entries`, copy the chunks of the `chosen` theses into it and return their count.

    `chosen` tells for each thesis number of `chunks` whether its chunks go in. One
    transaction holds the table and the copy, so a stopped copy leaves no table behind.
    """
    copied = 0
    with bench.transaction():
        create_entries(bench)
        with bench.cursor().copy(f"COPY entries ({COLUMNS}) FROM STDIN (FORMAT BINARY)") as copy:
            copy.write(COPY_HEADER)
            for shard in shards:
                rows = chunks.find_rows(shard.chunk_ids)
                keep = chosen[chunks.thesis_numbers[rows]]
                if not keep.any():
                    continue
                _, vectors = read_shard_vectors(run / OUTPUT, shard.number)
                kept = rows[keep]
                theses = [chunks.theses[int(number)] for number in chunks.thesis_numbers[kept]]
                copy.write(
                    encode_rows(
                        shard.chunk_ids[keep],
                        theses,
                        chunks.versions[kept],
                        vectors[shard.positions[keep]],
                    )
                )
                copied += len(kept)
            copy.write(COPY_TRAILER)
        index_entries(bench)
    return copied


def create_database(corpus: Corpus) -> None:
    """Create the database of `corpus` in bench-db, unless it exists."""
    with connect(bench_database("bench"), BENCH_PASSWORD) as server:
        found = server.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s", (corpus.database,)
        ).fetchone()
        if found is None:
            server.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(corpus.database)))


def choose_by_number(corpus: Corpus, shards: Sequence[Shard], chunks: Chunks) -> NDArray[np.bool_]:
    """Return for each thesis number of `chunks` whether the corpus holds its chunks."""
    exported = np.concatenate([chunks.find_rows(shard.chunk_ids) for shard in shards])
    counts = np.bincount(chunks.thesis_numbers[exported], minlength=len(chunks.theses))
    per_thesis = {chunks.theses[n]: int(count) for n, count in enumerate(counts) if count}
    targets = {query["target"] for query in read_queries(corpus)}
    theses = choose_theses(per_thesis, targets, corpus.chunks)
    print(
        f"{len(theses)} of {len(per_thesis)} theses, {len(targets - theses)} of"
        f" {len(targets)} targets without chunks"
    )
    return np.array([thesis in theses for thesis in chunks.theses], dtype=np.bool_)


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy the vectors of the whole university.")
    parser.add_argument("--corpus", choices=["university-3m", "university"], required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    corpus = CORPORA[args.corpus]
    create_database(corpus)
    started = time.monotonic()
    with connect_bench(corpus) as bench:
        if has_entries(bench):
            print(f"entries exists in {corpus.database}, nothing copied")
        else:
            shards = read_shards(args.run)
            with connect_university() as university:
                chunks = read_chunks(university)
            print(f"read {len(shards)} shards and {len(chunks.ids)} chunks")
            chosen = choose_by_number(corpus, shards, chunks)
            count = copy_entries(bench, args.run, shards, chunks, chosen)
            print(f"copied {count} entries in {time.monotonic() - started:.0f} s")
        # Statistics for the planner and a visibility map now, before autovacuum would add
        # them in the middle of a measurement. Also after a run stopped before this line.
        bench.execute("VACUUM ANALYZE entries")
        print(f"statistics ready after {time.monotonic() - started:.0f} s")


if __name__ == "__main__":
    main()
