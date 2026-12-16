"""Build neighbor graphs from pairs of chunks, without one vector per thesis.

Two theses can share a method or a data set in a few chapters while their averages differ.
Here thesis A gives each candidate thesis B a score: every chunk of A is matched with its
most similar chunk of B, and the score is the mean of the 3 best matches. The score is not
symmetric, B ranks A by the chunks of B.

Comparing every chunk with every chunk takes about 10^15 multiplications for v1, hours on
a CPU, and grows with the square of the corpus. So the 100 nearest theses by the chunk
mean are the candidates, and the chunk pairs rank them again, in minutes. A thesis outside
those 100 cannot become a neighbor.

Many theses share chunks that say nothing about their topic, such as the declaration of
authorship and acknowledgements (the summary counts the theses with such a chunk). Such
a chunk matches a chunk of nearly every candidate. The variant `chunk-pairs` therefore subtracts
from the matches of each chunk of A their mean over the candidates, so a chunk counts only
by how much better it fits B than the other candidates. The variant `chunk-pairs-raw`
keeps the plain matches. Both store the three best chunk pairs of each edge, the material
of the explanations, and the summary counts how often a declaration or acknowledgement
makes the best pair.

The chunk vectors are exported once to data/06-maps/chunk-vectors.npz. After a change of
the chunks in the database, delete that file.

Run from the repository root after thesis_vectors.py, with the password of the dev
database in EXPLORER_DATABASE_PASSWORD:

    uv run python experiments/06-maps/chunk_pairs.py
"""

from __future__ import annotations

import json
import struct
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from common import (
    GRAPH_K,
    MAP_ENTRIES_SQL,
    WORK_DIR,
    Matrix,
    Neighbors,
    connect_dev,
    find_nearest,
    join_current_public,
    load_vectors,
    read_theses,
    save_graph,
)

CHUNKS_FILE = WORK_DIR / "chunk-vectors.npz"
DIMENSION = 1024
CANDIDATES = 100
BEST_MATCHES = 3
# Rows of A multiplied at once: against 100 candidates as long as the longest thesis
# (2,274 chunks) the block of similarities takes 233 MB.
ROWS_AT_ONCE = 256
VARIANTS = ("chunk-pairs", "chunk-pairs-raw")

_CHUNKS_SQL = f"SELECT e.thesis_id, e.chunk_id, e.vector {MAP_ENTRIES_SQL}"

# Declarations of authorship and acknowledgements in Czech, Slovak and English. A rough
# net: it only counts how often such a chunk wins, it removes nothing.
_TEMPLATE_PATTERNS = [
    "%prohlašuji%",
    "%vyhlasujem%",
    "%i declare%",
    "%i hereby declare%",
    "%poděkování%",
    "%poďakovanie%",
    "%acknowledg%",
]
_TEMPLATE_SQL = f"""
SELECT k.id FROM chunks_sentences_1000.chunks k {join_current_public("k")}
WHERE k.text ILIKE ANY(%s)
"""


@dataclass(frozen=True)
class ChunkVectors:
    """The chunk vectors of the map, grouped by thesis in the order of theses.jsonl."""

    chunk_ids: npt.NDArray[np.int64]
    # In memory as float32, or as stored, float16 mapped from disk.
    vectors: Matrix | npt.NDArray[np.float16]
    # Row range of each thesis: its chunks are rows starts[t] to starts[t + 1].
    starts: npt.NDArray[np.int64]
    is_template: npt.NDArray[np.bool_]
    export_seconds: int

    def of(self, thesis: int) -> Matrix:
        rows = self.vectors[self.starts[thesis] : self.starts[thesis + 1]]
        return np.asarray(rows, dtype=np.float32)


def export_chunk_vectors(connection: Any, ids: list[str]) -> None:
    """Store the chunk vectors of the theses of the map, read in the binary form of pgvector.

    As text a vector takes several times the bytes and parses slowly. In the binary form a
    halfvec is a 4 byte header and big-endian 16-bit floats.
    """
    started = time.perf_counter()
    row_of = {thesis_id: row for row, thesis_id in enumerate(ids)}
    owners: list[int] = []
    chunk_ids: list[int] = []
    vectors: list[npt.NDArray[np.float16]] = []
    with connection.transaction(), connection.cursor(name="chunks", binary=True) as cursor:
        cursor.itersize = 20_000
        cursor.execute(_CHUNKS_SQL)
        for thesis_id, chunk_id, vector in cursor:
            if thesis_id in row_of:
                owners.append(row_of[thesis_id])
                chunk_ids.append(chunk_id)
                vectors.append(np.frombuffer(vector, dtype=">f2", offset=4))
    with connection.transaction():
        # ILIKE reads the text of all 960,000 chunks in about 30 s, the statement timeout
        # of the dev database.
        connection.execute("SET LOCAL statement_timeout = '5min'")
        templates = connection.execute(_TEMPLATE_SQL, (_TEMPLATE_PATTERNS,)).fetchall()
    order = np.argsort(np.array(owners), kind="stable")
    sorted_ids = np.array(chunk_ids, dtype=np.int64)[order]
    np.savez(
        CHUNKS_FILE,
        ids=np.array(ids),
        owners=np.array(owners, dtype=np.int32)[order],
        chunk_ids=sorted_ids,
        vectors=np.stack(vectors).astype(np.float16)[order],
        is_template=np.isin(sorted_ids, [row[0] for row in templates]),
        export_seconds=round(time.perf_counter() - started),
    )


def map_npz_member(path: Path, name: str) -> npt.NDArray[Any]:
    """Return the array `name` of the npz file `path` mapped from disk, without reading it.

    np.load reads a member of an npz file whole. np.savez stores the members uncompressed,
    so each member is a .npy file inside the archive, and its array can be mapped.
    """
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo(f"{name}.npy")
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"{path}: {name} is compressed and cannot be mapped")
    with path.open("rb") as file:
        # np.savez writes the zip64 extra field only into the local header, so its length
        # comes from there: the central directory says 0 bytes, and the offset would be off.
        file.seek(info.header_offset + 26)
        name_length, extra_length = struct.unpack("<2H", file.read(4))
        file.seek(info.header_offset + 30 + name_length + extra_length)
        version = np.lib.format.read_magic(file)
        if version == (1, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(file)
        else:
            shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(file)
        offset = file.tell()
    order = "F" if fortran_order else "C"
    return np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape, order=order)


def load_chunk_vectors(ids: list[str], *, mapped: bool = False) -> ChunkVectors:
    """Return the stored chunk vectors of the theses `ids`.

    With `mapped`, the vectors stay on disk and the chunks of a thesis are read when used.
    Loading all of them takes 6 GB of memory, too much to explain a few edges.
    """
    with np.load(CHUNKS_FILE) as stored:
        if stored["ids"].tolist() != ids:
            raise ValueError("chunk vectors: built for other theses, delete the file")
        counts = np.bincount(stored["owners"], minlength=len(ids))
        return ChunkVectors(
            chunk_ids=stored["chunk_ids"],
            vectors=(
                map_npz_member(CHUNKS_FILE, "vectors")
                if mapped
                else stored["vectors"].astype(np.float32)
            ),
            starts=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
            is_template=stored["is_template"],
            export_seconds=int(stored["export_seconds"]),
        )


def best_matches(own: Matrix, stacked: Matrix, segment_starts: npt.NDArray[np.int64]) -> Matrix:
    """Return, for each chunk of A and each candidate, the similarity of its best chunk there."""
    parts = [
        np.maximum.reduceat(own[row : row + ROWS_AT_ONCE] @ stacked.T, segment_starts, axis=1)
        for row in range(0, len(own), ROWS_AT_ONCE)
    ]
    return np.concatenate(parts)


def rank_by_chunk_pairs(chunks: ChunkVectors, candidates: Neighbors) -> dict[str, dict[str, Any]]:
    """Return per variant the `GRAPH_K` best candidates of each thesis, their scores and pairs.

    `pairs[t, j, m]` holds the chunk ids of the m-th best pair of thesis t and its j-th
    neighbor, `pair_similarities` their cosine. A thesis with fewer than `BEST_MATCHES`
    chunks has fewer pairs, and the rest hold -1 and NaN.
    """
    theses = len(candidates)
    result = {
        variant: {
            "neighbors": np.zeros((theses, GRAPH_K), dtype=np.int64),
            "similarities": np.zeros((theses, GRAPH_K), dtype=np.float32),
            "pairs": np.full((theses, GRAPH_K, BEST_MATCHES, 2), -1, dtype=np.int64),
            "pair_similarities": np.full((theses, GRAPH_K, BEST_MATCHES), np.nan, dtype=np.float32),
        }
        for variant in VARIANTS
    }
    for thesis in range(theses):
        own = chunks.of(thesis)
        others = candidates[thesis]
        sizes = np.array([len(chunks.of(other)) for other in others])
        segment_starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
        stacked = np.concatenate([chunks.of(other) for other in others])
        matches = best_matches(own, stacked, segment_starts)
        for variant, scored in (
            ("chunk-pairs", matches - matches.mean(axis=1, keepdims=True)),
            ("chunk-pairs-raw", matches),
        ):
            best_rows = np.argsort(-scored, axis=0)[:BEST_MATCHES]
            scores = np.take_along_axis(scored, best_rows, axis=0).mean(axis=0)
            kept = np.argsort(-scores)[:GRAPH_K]
            out = result[variant]
            out["neighbors"][thesis] = others[kept]
            out["similarities"][thesis] = scores[kept]
            for slot, column in enumerate(kept):
                start = segment_starts[column]
                segment = stacked[start : start + sizes[column]]
                for rank, row in enumerate(best_rows[:, column]):
                    similarities = segment @ own[row]
                    best = int(np.argmax(similarities))
                    own_chunk = chunks.chunk_ids[chunks.starts[thesis] + row]
                    other_chunk = chunks.chunk_ids[chunks.starts[others[column]] + best]
                    out["pairs"][thesis, slot, rank] = (own_chunk, other_chunk)
                    out["pair_similarities"][thesis, slot, rank] = similarities[best]
        if thesis % 500 == 0:
            print(f"  {thesis}/{theses} theses", file=sys.stderr)
    return result


def template_share(pairs: npt.NDArray[np.int64], chunks: ChunkVectors, k: int = 10) -> float:
    """Return the share of the edges to the first `k` neighbors whose best pair has a template."""
    templates = set(chunks.chunk_ids[chunks.is_template].tolist())
    best = pairs[:, :k, 0, :]
    hit = np.vectorize(lambda chunk_id: chunk_id in templates)(best).any(axis=2)
    return round(float(hit.mean()), 3)


def main() -> int:
    theses = read_theses()
    ids = [thesis.thesis_id for thesis in theses]
    if not CHUNKS_FILE.exists():
        export_chunk_vectors(connect_dev(), ids)
    chunks = load_chunk_vectors(ids)
    candidates, _ = find_nearest(load_vectors("chunk-mean", ids), CANDIDATES)
    started = time.perf_counter()
    result = rank_by_chunk_pairs(chunks, candidates)
    seconds = time.perf_counter() - started
    with_template = [
        chunks.is_template[chunks.starts[thesis] : chunks.starts[thesis + 1]].any()
        for thesis in range(len(ids))
    ]
    summary: dict[str, Any] = {
        "chunks": len(chunks.chunk_ids),
        "template_chunks": int(chunks.is_template.sum()),
        "theses_with_template": int(sum(with_template)),
        "candidates": CANDIDATES,
        "export_seconds": chunks.export_seconds,
        "rank_seconds": round(seconds),
    }
    for variant, arrays in result.items():
        neighbors = arrays.pop("neighbors")
        similarities = arrays.pop("similarities")
        save_graph(variant, ids, neighbors, similarities, arrays)
        summary[f"template_best_pair {variant}"] = template_share(arrays["pairs"], chunks)
    (WORK_DIR / "chunk-pairs-summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
