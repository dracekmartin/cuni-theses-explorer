"""Find the 200 chunks nearest to each query of eval/v1 among all vectors of bench-db.

They are the reference for the recall of every index under test, and their run, the setup
`exact`, is the reference for MRR@10 and nDCG@10. numpy compares all queries with one block
of vectors at a time, so it reads the vectors once instead of once per query. It computes
the cosine in float32 from the float16 values of halfvec, as pgvector does, but sums in
another order, so a score can differ from that of pgvector in its last digits.

Usage, from the root of the repository, where <data> is data/08-index-scale/ of the main
checkout:
    uv run python experiments/08-index-scale/exact_search.py
    uv run python eval/score.py --version v1 --results <data>/results/exact.json
"""

from __future__ import annotations

import time

import numpy as np
from common import (
    DEPTH,
    DIMENSION,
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


def read_entries(
    bench: Connection[TupleRow],
) -> tuple[NDArray[np.int64], list[str], NDArray[np.float16]]:
    """Return the chunk id, the thesis and the vector of every entry, by chunk id."""
    row = bench.execute("SELECT count(*) FROM entries").fetchone()
    assert row is not None
    count: int = row[0]
    chunk_ids = np.empty(count, dtype=np.int64)
    theses: list[str] = []
    vectors = np.empty((count, DIMENSION), dtype=np.float16)
    with bench.transaction(), bench.cursor(name="entries", binary=True) as cursor:
        cursor.itersize = 10_000
        cursor.execute("SELECT chunk_id, thesis_id, vector FROM entries ORDER BY chunk_id")
        for number, (chunk_id, thesis_id, vector) in enumerate(cursor):
            chunk_ids[number] = chunk_id
            theses.append(thesis_id)
            vectors[number] = vector
    return chunk_ids, theses, vectors


def find_nearest(
    queries: NDArray[np.float32], vectors: NDArray[np.float16], depth: int
) -> tuple[NDArray[np.intp], NDArray[np.float32]]:
    """Return the rows of the `depth` vectors nearest to each query, and their cosines.

    The best come first, and of equal cosines the lower row, which is the lower chunk id, as
    in the exact search of explorer.indexes.dense. Unlike there, a tie at the last place
    keeps any of the tied rows.
    """
    queries = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    best_rows = np.empty((len(queries), 0), dtype=np.intp)
    best_scores = np.empty((len(queries), 0), dtype=np.float32)
    for start in range(0, len(vectors), BLOCK):
        block = vectors[start : start + BLOCK].astype(np.float32)
        block /= np.linalg.norm(block, axis=1, keepdims=True)
        scores = queries @ block.T
        columns = best_columns(scores, depth)
        rows = np.hstack([best_rows, columns + start])
        merged = np.hstack([best_scores, np.take_along_axis(scores, columns, axis=1)])
        keep = best_columns(merged, depth)
        best_rows = np.take_along_axis(rows, keep, axis=1)
        best_scores = np.take_along_axis(merged, keep, axis=1)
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
    query_ids, queries = load_query_vectors()
    started = time.monotonic()
    with connect_bench() as bench:
        chunk_ids, theses, vectors = read_entries(bench)
    print(f"read {len(chunk_ids)} vectors in {time.monotonic() - started:.0f} s")
    started = time.monotonic()
    rows, scores = find_nearest(queries, vectors, DEPTH)
    seconds = time.monotonic() - started
    print(f"searched {len(query_ids)} queries in {seconds:.0f} s")
    np.savez(
        find_data_folder() / "exact.npz",
        query_ids=np.array(query_ids),
        chunk_ids=chunk_ids[rows],
        scores=scores,
    )
    rankings = {
        query_id: rank_theses(
            [
                (theses[row], float(score))
                for row, score in zip(rows[number], scores[number], strict=True)
            ]
        )
        for number, query_id in enumerate(query_ids)
    }
    run = write_run("exact", rankings)
    results = write_results(
        "exact",
        "Exact search: each query compared with every vector, the reference of the variants.",
        run,
        {"search": "exact, numpy over all vectors"},
        {"chunks": len(chunk_ids), "search_seconds": round(seconds, 1)},
    )
    print(f"wrote {results}")


if __name__ == "__main__":
    main()
