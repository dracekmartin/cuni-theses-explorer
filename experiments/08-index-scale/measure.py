"""Build each index under test in bench-db, search the queries of a corpus and record the costs.

The variants:
- hnsw: HNSW over halfvec as explorer.indexes.dense creates it, for each `m` and
  `ef_construction` of the grid, searched with each `ef_search`.
- binary: HNSW over `binary_quantize(vector)::bit(1024)` by Hamming distance. The cosine of
  the full vectors orders the candidates that it finds.
- diskann: the DiskANN index of pgvectorscale over the vectors cast to `vector(1024)`, which
  is the only type it indexes. Its own rescoring reads the indexed column from the table and
  fails on a cast. The rescoring is off, and the candidates are ordered as in binary.
- theses-mean: the nearest theses by the mean vector of their chunks, then an exact search
  among the chunks of these theses only.
- theses-text: the same with the vectors of the title and abstract of each thesis from
  encode_thesis_texts.py, which embeds those of v1 only. A thesis is as near as the nearest
  of its texts.
- exact-db: an exact search in PostgreSQL, only for the time of a query without an index.

Each setting of the variants other than exact-db searches every query for the 200 nearest chunks,
writes a run and a results file, and eval/score.py adds the metrics. The cost holds the
recall@100 of chunks against exact_search.py and the median and 95th percentile of the time
of a query, measured after queries warm the cache: every query for the first setting after
a build, 100 for the others. A build adds its time, the size of what it built, the memory of
the container and the notices of the build. A build is skipped when the results files of all
its settings have metrics, so a stopped run continues with the build it did not finish.

Usage, from the root of the repository, for v1 or with `--corpus` for another corpus of
common.py:
    uv run python experiments/08-index-scale/measure.py hnsw [--m 16] [--ef-construction 64]
    uv run python experiments/08-index-scale/measure.py binary
    uv run python experiments/08-index-scale/measure.py diskann
    uv run python experiments/08-index-scale/measure.py theses-mean
    uv run python experiments/08-index-scale/measure.py theses-text
    uv run python experiments/08-index-scale/measure.py exact-db
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, LiteralString

import numpy as np
from common import (
    CORPORA,
    DEPTH,
    DIMENSION,
    REPO_ROOT,
    Corpus,
    as_halfvec_text,
    connect_bench,
    find_data_folder,
    load_query_vectors,
    rank_theses,
    write_results,
    write_run,
)
from numpy.typing import NDArray
from psycopg import Connection, sql
from psycopg.errors import Diagnostic
from psycopg.rows import TupleRow

HNSW_M = (16, 24, 32)
HNSW_EF_CONSTRUCTION = (64, 128, 200)
EF_SEARCH = (200, 400, 1000)
# The candidates of binary and diskann, which the cosine of the full vectors orders.
CANDIDATES = (400, 1000, 2000)
THESES = (20, 50, 100, 200)
# The number of queries that warm the cache before the measured pass of a setting. The first
# setting after a build runs every query once instead: on 3 million chunks the index and the
# table outgrow shared_buffers, and after 100 queries HNSW with ef_search 200 was still
# slower than the next setting, 400, which does more work.
WARM_UP = 100
# An exact search reads every vector for each query, so a sample gives its time.
EXACT_SAMPLE = 100
CONTAINER = "explorer-index-scale-bench-db-1"
# The index under test, dropped after its measurement, so the planner never picks another.
INDEX = "entries_test"

# The workers as index_build_workers in config/deployment/dev.toml. The memory leaves room
# for the graph of m 32, which is larger than the 3 GB that index build 1 needs.
BUILD_SETTINGS: tuple[LiteralString, ...] = (
    "SET maintenance_work_mem = '4GB'",
    "SET max_parallel_maintenance_workers = 4",
)
HNSW_SEARCH: LiteralString = (
    "SELECT chunk_id, thesis_id, 1 - (vector <=> %(q)s::halfvec) FROM entries"
    " ORDER BY vector <=> %(q)s::halfvec LIMIT %(depth)s"
)
BINARY_SEARCH: LiteralString = (
    "SELECT chunk_id, thesis_id, 1 - (vector <=> %(q)s::halfvec) AS score FROM ("
    " SELECT chunk_id, thesis_id, vector FROM entries"
    " ORDER BY binary_quantize(vector)::bit(1024) <~> binary_quantize(%(q)s::halfvec)"
    " LIMIT %(candidates)s) AS found"
    " ORDER BY score DESC, chunk_id LIMIT %(depth)s"
)
DISKANN_SEARCH: LiteralString = (
    "SELECT chunk_id, thesis_id, 1 - (vector <=> %(q)s::halfvec) AS score FROM ("
    " SELECT chunk_id, thesis_id, vector FROM entries"
    " ORDER BY vector::vector(1024) <=> %(q)s::vector(1024)"
    " LIMIT %(candidates)s) AS found"
    " ORDER BY score DESC, chunk_id LIMIT %(depth)s"
)
THESES_SEARCH: LiteralString = (
    "SELECT chunk_id, thesis_id, 1 - (vector <=> %(q)s::halfvec) AS score FROM entries"
    " WHERE thesis_id IN ("
    "  SELECT thesis_id FROM thesis_means ORDER BY vector <=> %(q)s::halfvec LIMIT %(theses)s)"
    " ORDER BY score DESC, chunk_id LIMIT %(depth)s"
)
THESIS_TEXTS_SEARCH: LiteralString = (
    "SELECT chunk_id, thesis_id, 1 - (vector <=> %(q)s::halfvec) AS score FROM entries"
    " WHERE thesis_id IN ("
    "  SELECT thesis_id FROM thesis_texts GROUP BY thesis_id"
    "  ORDER BY min(vector <=> %(q)s::halfvec), thesis_id LIMIT %(theses)s)"
    " ORDER BY score DESC, chunk_id LIMIT %(depth)s"
)
EXACT_SEARCH: LiteralString = (
    "SELECT chunk_id, thesis_id, 1 - (vector <=> %(q)s::halfvec) FROM entries"
    " ORDER BY vector <=> %(q)s::halfvec, chunk_id LIMIT %(depth)s"
)

Found = list[tuple[int, str, float]]


@dataclass(frozen=True, slots=True)
class Build:
    seconds: float
    size_bytes: int
    memory_before_bytes: int
    memory_peak_bytes: int
    # pgvector tells by a notice when the graph outgrows maintenance_work_mem and the build
    # goes on much slower on disk. pgvectorscale warns when its cache of neighbors fills up
    # and asks for more maintenance_work_mem.
    notices: tuple[str, ...]


class MemorySampler:
    """Reads the memory of the container every second while it is entered.

    It counts the anonymous and shared memory of the cgroup: the processes of PostgreSQL,
    its shared buffers and the graph that a parallel build keeps in shared memory. The page
    cache is left out, because the kernel takes it back when memory runs short.
    """

    def __init__(self) -> None:
        self.before = 0
        self.peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def __enter__(self) -> MemorySampler:
        self.before = self.peak = read_memory()
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, read_memory())

    def _sample(self) -> None:
        while not self._stop.wait(1):
            self.peak = max(self.peak, read_memory())


def read_memory() -> int:
    stat = subprocess.run(
        ["docker", "exec", CONTAINER, "cat", "/sys/fs/cgroup/memory.stat"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    values = dict(line.split() for line in stat.splitlines())
    return int(values["anon"]) + int(values["shmem"])


def build(
    bench: Connection[TupleRow],
    create: sql.SQL | sql.Composed | Callable[[], None],
    relation: str,
) -> Build:
    """Run `create`, a statement or a function that creates `relation`, and return the cost."""
    for setting in BUILD_SETTINGS:
        bench.execute(setting)
    notices: list[str] = []

    def keep(notice: Diagnostic) -> None:
        parts = (notice.message_primary, notice.message_detail)
        notices.append(". ".join(part for part in parts if part))

    bench.add_notice_handler(keep)
    try:
        with MemorySampler() as memory:
            started = time.monotonic()
            if callable(create):
                create()
            else:
                bench.execute(create)
            seconds = time.monotonic() - started
    finally:
        bench.remove_notice_handler(keep)
    row = bench.execute("SELECT pg_total_relation_size(%s)", (relation,)).fetchone()
    assert row is not None
    print(f"built {relation} in {seconds:.0f} s, {row[0] / 2**30:.2f} GB")
    return Build(seconds, row[0], memory.before, memory.peak, tuple(notices))


def build_settings_statement(settings: Mapping[str, str]) -> sql.Composed | None:
    """Return one statement that sets all `settings` for the transaction, as dense.py does."""
    if not settings:
        return None
    calls = (
        sql.SQL("set_config({}, {}, true)").format(sql.Literal(name), sql.Literal(value))
        for name, value in settings.items()
    )
    return sql.SQL("SELECT {}").format(sql.SQL(", ").join(calls))


def check_plan(
    bench: Connection[TupleRow],
    statement: LiteralString,
    values: Mapping[str, str | int],
    configure: sql.Composed | None,
    index: str,
) -> None:
    """Fail unless the plan of `statement` reads `index`.

    Without the index the planner reads the whole table, which gives a recall of almost 1
    and slow queries that would pass for a result of the variant.
    """
    with bench.transaction():
        if configure is not None:
            bench.execute(configure)
        plan = "\n".join(str(row[0]) for row in bench.execute("EXPLAIN " + statement, values))
    if index not in plan:
        raise RuntimeError(f"the plan does not read {index}:\n{plan}")


def search_all(
    bench: Connection[TupleRow],
    queries: NDArray[np.float32],
    statement: LiteralString,
    params: Mapping[str, int],
    settings: Mapping[str, str],
    index: str | None,
    warm_up: int = WARM_UP,
) -> tuple[list[Found], list[float]]:
    """Return the chunks found for each query, best first, and the seconds of each query.

    Each query runs in a transaction of its own that sets `settings` in one statement first,
    as explorer.indexes.dense runs it. The time leaves out the conversion of the query
    vector to text, which is the same for every variant. The plan of the first query must
    read `index`, if one is given. The first `warm_up` queries run once before the measured
    pass.
    """
    texts = [as_halfvec_text(query) for query in queries]
    configure = build_settings_statement(settings)
    if index is not None:
        check_plan(bench, statement, {"q": texts[0], "depth": DEPTH, **params}, configure, index)
    order = [*range(min(warm_up, len(queries))), *range(len(queries))]
    found: list[Found] = []
    seconds: list[float] = []
    for number in order:
        values = {"q": texts[number], "depth": DEPTH, **params}
        started = time.perf_counter()
        with bench.transaction():
            if configure is not None:
                bench.execute(configure)
            rows = bench.execute(statement, values).fetchall()
        seconds.append(time.perf_counter() - started)
        # HNSW orders by its own normalized copies of the vectors, as in explorer.indexes.dense.
        chunks = [(row[0], row[1], float(row[2])) for row in rows]
        found.append(sorted(chunks, key=lambda chunk: (-chunk[2], chunk[0])))
    skipped = len(order) - len(queries)
    return found[skipped:], seconds[skipped:]


def warm_up_for(position: int, queries: NDArray[np.float32]) -> int:
    """Return how many queries warm the cache for the setting at `position` after a build."""
    return len(queries) if position == 0 else WARM_UP


def is_measured(corpus: Corpus, setup: str) -> bool:
    path = find_data_folder(corpus) / "results" / f"{setup}.json"
    return path.exists() and "metrics" in json.loads(path.read_text(encoding="utf-8"))


def record(
    corpus: Corpus,
    setup: str,
    description: str,
    found: Sequence[Found],
    seconds: Sequence[float],
    strategy: Mapping[str, Any],
    built: Build | None,
    extra: Mapping[str, Any] | None = None,
) -> None:
    """Write the run and the results file of one setting, and let eval/score.py score it.

    `extra` adds costs that the build does not measure.
    """
    exact = np.load(find_data_folder(corpus) / "exact.npz")
    query_ids = [str(query_id) for query_id in exact["query_ids"]]
    # Each access to an array of the file reads it from the archive again.
    exact_chunks = exact["chunk_ids"]
    recall = statistics.mean(
        len({chunk for chunk, _, _ in chunks[:100]} & set(exact_chunks[n, :100].tolist())) / 100
        for n, chunks in enumerate(found)
    )
    rankings = {
        query_id: rank_theses([(thesis, score) for _, thesis, score in found[n]])
        for n, query_id in enumerate(query_ids)
    }
    cost: dict[str, Any] = {
        "recall_at_100": round(recall, 4),
        "query_ms_median": round(statistics.median(seconds) * 1000, 1),
        "query_ms_p95": round(float(np.percentile(seconds, 95)) * 1000, 1),
    }
    if built is not None:
        cost |= {
            "index_seconds": round(built.seconds, 1),
            "index_bytes": built.size_bytes,
            "memory_before_bytes": built.memory_before_bytes,
            "memory_peak_bytes": built.memory_peak_bytes,
        }
        if built.notices:
            cost["build_notices"] = list(built.notices)
    if extra is not None:
        cost |= extra
    run = write_run(corpus, setup, rankings)
    path = write_results(corpus, setup, description, run, strategy, cost)
    score = REPO_ROOT / "eval" / "score.py"
    subprocess.run(
        [sys.executable, str(score), "--version", corpus.eval_version, "--results", str(path)],
        check=True,
    )
    print(f"{setup}: recall@100 {recall:.4f}, median {cost['query_ms_median']} ms")


def load_queries(corpus: Corpus) -> NDArray[np.float32]:
    query_ids, queries = load_query_vectors(corpus)
    exact = np.load(find_data_folder(corpus) / "exact.npz")
    # The recall pairs the chunks of each query with those of exact_search.py by position.
    assert [str(query_id) for query_id in exact["query_ids"]] == query_ids
    return queries


def drop_index(bench: Connection[TupleRow]) -> None:
    bench.execute(sql.SQL("DROP INDEX IF EXISTS {}").format(sql.Identifier(INDEX)))


def measure_hnsw(bench: Connection[TupleRow], corpus: Corpus, m: int, ef_construction: int) -> None:
    setups = {ef: f"hnsw-m{m}-efc{ef_construction}-ef{ef}" for ef in EF_SEARCH}
    if all(is_measured(corpus, setup) for setup in setups.values()):
        return
    queries = load_queries(corpus)
    drop_index(bench)
    statement = sql.SQL(
        "CREATE INDEX {} ON entries USING hnsw (vector halfvec_cosine_ops)"
        " WITH (m = {}, ef_construction = {})"
    ).format(sql.Identifier(INDEX), sql.Literal(m), sql.Literal(ef_construction))
    built = build(bench, statement, INDEX)
    for position, (ef, setup) in enumerate(setups.items()):
        settings = {"hnsw.iterative_scan": "strict_order", "hnsw.ef_search": str(ef)}
        found, seconds = search_all(
            bench, queries, HNSW_SEARCH, {}, settings, INDEX, warm_up_for(position, queries)
        )
        strategy = {"index": "hnsw", "m": m, "ef_construction": ef_construction, "ef_search": ef}
        description = f"HNSW over halfvec, m {m}, ef_construction {ef_construction}."
        record(corpus, setup, description, found, seconds, strategy, built)
    drop_index(bench)


def measure_binary(bench: Connection[TupleRow], corpus: Corpus) -> None:
    setups = {count: f"binary-c{count}" for count in CANDIDATES}
    if all(is_measured(corpus, setup) for setup in setups.values()):
        return
    queries = load_queries(corpus)
    drop_index(bench)
    statement = sql.SQL(
        "CREATE INDEX {} ON entries"
        " USING hnsw ((binary_quantize(vector)::bit(1024)) bit_hamming_ops)"
    ).format(sql.Identifier(INDEX))
    built = build(bench, statement, INDEX)
    for position, (count, setup) in enumerate(setups.items()):
        # ef_search stops at 1000, and the iterative scan finds the candidates beyond it.
        ef = min(count, 1000)
        settings = {"hnsw.iterative_scan": "strict_order", "hnsw.ef_search": str(ef)}
        params = {"candidates": count}
        found, seconds = search_all(
            bench, queries, BINARY_SEARCH, params, settings, INDEX, warm_up_for(position, queries)
        )
        strategy = {
            "index": "hnsw over binary_quantize",
            "m": 16,
            "ef_construction": 64,
            "ef_search": ef,
        }
        description = f"HNSW over binary vectors, {count} candidates rescored by halfvec."
        record(corpus, setup, description, found, seconds, {**strategy, "candidates": count}, built)
    drop_index(bench)


def measure_diskann(bench: Connection[TupleRow], corpus: Corpus) -> None:
    setups = {count: f"diskann-c{count}" for count in CANDIDATES}
    if all(is_measured(corpus, setup) for setup in setups.values()):
        return
    queries = load_queries(corpus)
    drop_index(bench)
    bench.execute("CREATE EXTENSION IF NOT EXISTS vectorscale")
    # One bit per dimension as in binary, with the threshold of each dimension at its mean.
    statement = sql.SQL(
        "CREATE INDEX {} ON entries USING diskann ((vector::vector(1024)) vector_cosine_ops)"
        " WITH (storage_layout = memory_optimized, num_bits_per_dimension = 1,"
        " num_neighbors = 50, search_list_size = 100, max_alpha = 1.2)"
    ).format(sql.Identifier(INDEX))
    built = build(bench, statement, INDEX)
    for position, (count, setup) in enumerate(setups.items()):
        # The search list holds as many vectors as there are candidates. The variant binary
        # does the same with ef_search, which stops at 1000.
        settings = {
            "diskann.query_search_list_size": str(count),
            "diskann.query_rescore": "0",
        }
        params = {"candidates": count}
        found, seconds = search_all(
            bench, queries, DISKANN_SEARCH, params, settings, INDEX, warm_up_for(position, queries)
        )
        strategy = {
            "index": "diskann over vector(1024), pgvectorscale 0.9.1",
            "storage_layout": "memory_optimized",
            "num_bits_per_dimension": 1,
            "num_neighbors": 50,
            "search_list_size": 100,
            "max_alpha": 1.2,
            "query_search_list_size": count,
            "query_rescore": 0,
            "candidates": count,
        }
        description = (
            f"DiskANN over vector(1024) with 1-bit compression,"
            f" {count} candidates rescored by halfvec."
        )
        record(corpus, setup, description, found, seconds, strategy, built)
    drop_index(bench)


def measure_theses_mean(bench: Connection[TupleRow], corpus: Corpus) -> None:
    setups = {count: f"theses-mean-n{count}" for count in THESES}
    if all(is_measured(corpus, setup) for setup in setups.values()):
        return
    queries = load_queries(corpus)
    drop_index(bench)
    bench.execute("DROP TABLE IF EXISTS thesis_means")
    # pgvector averages halfvec without normalizing. The cosine ignores the length anyway.
    statement = sql.SQL(
        "CREATE TABLE thesis_means AS"
        " SELECT thesis_id, avg(vector) AS vector FROM entries GROUP BY thesis_id"
    )
    built = build(bench, statement, "thesis_means")
    bench.execute("ANALYZE thesis_means")
    kind = "the mean of their chunks"
    search_theses(bench, corpus, queries, setups, THESES_SEARCH, kind, built)


def measure_theses_text(bench: Connection[TupleRow], corpus: Corpus) -> None:
    setups = {count: f"theses-text-n{count}" for count in THESES}
    if all(is_measured(corpus, setup) for setup in setups.values()):
        return
    queries = load_queries(corpus)
    drop_index(bench)
    texts = np.load(find_data_folder(corpus) / "thesis_texts.npz")
    rows = [
        (str(thesis_id), str(language), as_halfvec_text(vector))
        for thesis_id, language, vector in zip(
            texts["thesis_ids"],
            texts["languages"],
            texts["vectors"].astype(np.float32),
            strict=True,
        )
    ]
    # Most of the cost of these vectors is their embedding, which the database does not see.
    embedding = {"embedding_seconds": round(float(texts["seconds"]), 1), "texts": len(rows)}
    bench.execute("DROP TABLE IF EXISTS thesis_texts")
    built = build(bench, lambda: copy_thesis_texts(bench, rows), "thesis_texts")
    bench.execute("ANALYZE thesis_texts")
    kind = "the vectors of their title and abstract"
    search_theses(bench, corpus, queries, setups, THESIS_TEXTS_SEARCH, kind, built, embedding)


def copy_thesis_texts(bench: Connection[TupleRow], rows: Sequence[tuple[str, str, str]]) -> None:
    """Create the table thesis_texts from rows of a thesis id, a language and a vector as text."""
    with bench.transaction():
        bench.execute(
            sql.SQL(
                "CREATE TABLE thesis_texts (thesis_id text NOT NULL, language text NOT NULL,"
                " vector halfvec({}) NOT NULL)"
            ).format(sql.Literal(DIMENSION))
        )
        with (
            bench.cursor() as cursor,
            cursor.copy("COPY thesis_texts (thesis_id, language, vector) FROM STDIN") as copy,
        ):
            for row in rows:
                copy.write_row(row)


def search_theses(
    bench: Connection[TupleRow],
    corpus: Corpus,
    queries: NDArray[np.float32],
    setups: Mapping[int, str],
    statement: LiteralString,
    kind: str,
    built: Build,
    extra: Mapping[str, Any] | None = None,
) -> None:
    """Measure the search through the nearest theses by `kind` for each count of theses."""
    for position, (count, setup) in enumerate(setups.items()):
        warm_up = warm_up_for(position, queries)
        found, seconds = search_all(
            bench, queries, statement, {"theses": count}, {}, "entries_version", warm_up
        )
        strategy = {"index": f"theses by {kind}, exact", "theses": count}
        description = f"The {count} nearest theses by {kind}, then their chunks."
        record(corpus, setup, description, found, seconds, strategy, built, extra)


def measure_exact_db(bench: Connection[TupleRow], corpus: Corpus) -> None:
    queries = load_queries(corpus)[:EXACT_SAMPLE]
    drop_index(bench)
    settings = {"enable_indexscan": "off"}
    _, seconds = search_all(bench, queries, EXACT_SEARCH, {}, settings, None, warm_up=5)
    times = {
        "queries": len(seconds),
        "query_ms_median": round(statistics.median(seconds) * 1000, 1),
        "query_ms_p95": round(float(np.percentile(seconds, 95)) * 1000, 1),
    }
    path = find_data_folder(corpus) / "results" / "exact-db.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(times, indent=2) + "\n", encoding="utf-8")
    print(f"exact-db: {times}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the indexes under test on a corpus.")
    parser.add_argument(
        "variant",
        choices=["hnsw", "binary", "diskann", "theses-mean", "theses-text", "exact-db"],
    )
    parser.add_argument("--corpus", choices=list(CORPORA), default="v1")
    parser.add_argument("--m", type=int, choices=HNSW_M)
    parser.add_argument("--ef-construction", type=int, choices=HNSW_EF_CONSTRUCTION)
    args = parser.parse_args()
    corpus = CORPORA[args.corpus]
    if args.variant == "theses-text" and corpus.name != "v1":
        parser.error("theses-text has the vectors of the theses of v1 only")
    with connect_bench(corpus) as bench:
        # The notices of a build show as they come, because a build on disk can take hours.
        bench.add_notice_handler(lambda notice: print(f"notice: {notice.message_primary}"))
        if args.variant == "hnsw":
            for m in [args.m] if args.m else HNSW_M:
                for ef_construction in (
                    [args.ef_construction] if args.ef_construction else HNSW_EF_CONSTRUCTION
                ):
                    measure_hnsw(bench, corpus, m, ef_construction)
        elif args.variant == "binary":
            measure_binary(bench, corpus)
        elif args.variant == "diskann":
            measure_diskann(bench, corpus)
        elif args.variant == "theses-mean":
            measure_theses_mean(bench, corpus)
        elif args.variant == "theses-text":
            measure_theses_text(bench, corpus)
        else:
            measure_exact_db(bench, corpus)


if __name__ == "__main__":
    main()
