"""Find the 200 chunks nearest to each query of a corpus among all its vectors in bench-db.

They are the reference for the recall of every index under test, and their run, the setup
`exact`, is the reference for MRR@10 and nDCG@10. numpy compares all queries with one block
of vectors at a time, so it reads the vectors once instead of once per query. It holds only
one block in memory, because the vectors of the whole university take 63 GB. It computes
the cosine in float32 from the float16 values of halfvec, as pgvector does, but sums in
another order, so a score can differ from that of pgvector in its last digits.

Usage, from the root of the repository, where <data> is the folder of the corpus in
data/08-index-scale/ of the main checkout and <version> its version of eval:
    uv run python experiments/08-index-scale/exact_search.py [--corpus university-3m]
    uv run python eval/score.py --version <version> --results <data>/results/exact.json
"""

from __future__ import annotations

import argparse
import time
from array import array
from collections.abc import Iterable, Iterator

import numpy as np
from common import (
    CORPORA,
    DEPTH,
    DIMENSION,
    ThesisNumbers,
    connect_bench,
    find_data_folder,
    load_query_vectors,
    rank_theses,
    write_results,
    write_run,
)
from numpy.typing import NDArray
from psycopg import Connection
from psycopg.rows import TupleRow

# Rows of vectors per step. A step holds about 1.5 GB: the block in float32, its scores
# against all queries, their negation and the indexes that argpartition sorts.
BLOCK = 50_000


class Entries:
    """The chunk id and the thesis of each entry that read_vectors has passed on, by row."""

    def __init__(self) -> None:
        self.chunk_ids = array("q")
        self._thesis_numbers = array("i")
        self._numbers = ThesisNumbers()

    def add(self, chunk_id: int, thesis_id: str) -> None:
        self.chunk_ids.append(chunk_id)
        self._thesis_numbers.append(self._numbers.number(thesis_id))

    def thesis(self, row: int) -> str:
        return self._numbers.theses[self._thesis_numbers[row]]


def read_vectors(bench: Connection[TupleRow], entries: Entries) -> Iterator[NDArray[np.float16]]:
    """Yield the vectors of all entries by chunk id, `BLOCK` at a time, noting rows in `entries`."""
    block = np.empty((BLOCK, DIMENSION), dtype=np.float16)
    filled = 0
    with bench.transaction(), bench.cursor(name="entries", binary=True) as cursor:
        cursor.itersize = 10_000
        cursor.execute("SELECT chunk_id, thesis_id, vector FROM entries ORDER BY chunk_id")
        for chunk_id, thesis_id, vector in cursor:
            entries.add(chunk_id, thesis_id)
            block[filled] = vector
            filled += 1
            if filled == BLOCK:
                yield block
                block = np.empty((BLOCK, DIMENSION), dtype=np.float16)
                filled = 0
    if filled:
        yield block[:filled]


def find_nearest(
    queries: NDArray[np.float32], blocks: Iterable[NDArray[np.float16]], depth: int
) -> tuple[NDArray[np.intp], NDArray[np.float32]]:
    """Return the rows of the `depth` vectors nearest to each query, and their cosines.

    `blocks` hold the vectors in the order of their rows. The best come first, and of equal
    cosines the lower row, which is the lower chunk id, as in the exact search of
    explorer.indexes.dense. Unlike there, a tie at the last place keeps any of the tied rows.
    """
    queries = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    best_rows = np.empty((len(queries), 0), dtype=np.intp)
    best_scores = np.empty((len(queries), 0), dtype=np.float32)
    start = 0
    for vectors in blocks:
        block = vectors.astype(np.float32)
        block /= np.linalg.norm(block, axis=1, keepdims=True)
        scores = queries @ block.T
        columns = best_columns(scores, depth)
        rows = np.hstack([best_rows, columns + start])
        merged = np.hstack([best_scores, np.take_along_axis(scores, columns, axis=1)])
        keep = best_columns(merged, depth)
        best_rows = np.take_along_axis(rows, keep, axis=1)
        best_scores = np.take_along_axis(merged, keep, axis=1)
        start += len(block)
    order = np.lexsort((best_rows, -best_scores), axis=1)
    return np.take_along_axis(best_rows, order, axis=1), np.take_along_axis(
        best_scores, order, axis=1
    )


def best_columns(scores: NDArray[np.float32], depth: int) -> NDArray[np.intp]:
    """Return the columns of the `depth` highest scores in each row, in no order."""
    if scores.shape[1] <= depth:
        return np.broadcast_to(np.arange(scores.shape[1]), scores.shape)
    return np.argpartition(-scores, depth - 1, axis=1)[:, :depth]


def main() -> None:
    parser = argparse.ArgumentParser(description="Search every query of a corpus exactly.")
    parser.add_argument("--corpus", choices=list(CORPORA), default="v1")
    corpus = CORPORA[parser.parse_args().corpus]
    query_ids, queries = load_query_vectors(corpus)
    entries = Entries()
    started = time.monotonic()
    with connect_bench(corpus) as bench:
        rows, scores = find_nearest(queries, read_vectors(bench, entries), DEPTH)
    seconds = time.monotonic() - started
    chunk_ids = np.frombuffer(entries.chunk_ids, dtype=np.int64)
    print(f"read {len(chunk_ids)} vectors and searched {len(query_ids)} queries in {seconds:.0f} s")
    np.savez(
        find_data_folder(corpus) / "exact.npz",
        query_ids=np.array(query_ids),
        chunk_ids=chunk_ids[rows],
        scores=scores,
    )
    rankings = {
        query_id: rank_theses(
            [
                (entries.thesis(row), float(score))
                for row, score in zip(rows[number].tolist(), scores[number], strict=True)
            ]
        )
        for number, query_id in enumerate(query_ids)
    }
    run = write_run(corpus, "exact", rankings)
    results = write_results(
        corpus,
        "exact",
        "Exact search: each query compared with every vector, the reference of the variants.",
        run,
        {"search": "exact, numpy over all vectors"},
        {"chunks": len(chunk_ids), "read_and_search_seconds": round(seconds, 1)},
    )
    print(f"wrote {results}")


if __name__ == "__main__":
    main()
