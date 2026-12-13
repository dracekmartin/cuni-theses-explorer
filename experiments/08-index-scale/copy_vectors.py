"""Copy the vectors of index build 1 from the development database into bench-db.

The table `entries` gets the columns of an index build and its index on the thesis and
version (explorer.indexes.dense), but no HNSW: each variant creates its own index. Once the
table exists, the script changes nothing, and `docker compose ... down -v` starts over.

Usage, from the root of the repository:
    docker compose -f experiments/08-index-scale/compose.yaml up --wait
    EXPLORER_DATABASE_PASSWORD=... uv run python experiments/08-index-scale/copy_vectors.py
"""

from __future__ import annotations

import time

from common import DIMENSION, connect_bench, connect_dev
from psycopg import Connection, sql
from psycopg.rows import TupleRow

SOURCE = "index_1.entries"
COLUMNS = "chunk_id, thesis_id, version, source, vector"


def has_entries(bench: Connection[TupleRow]) -> bool:
    found = bench.execute("SELECT to_regclass('entries')").fetchone()
    return found is not None and found[0] is not None


def copy_entries(dev: Connection[TupleRow], bench: Connection[TupleRow]) -> int:
    """Create `entries`, copy every entry of index build 1 into it and return their count.

    One transaction holds the table and the copy, so a stopped copy leaves no table behind.
    The binary form of COPY passes the vectors as they are stored, which both servers read
    alike because they run the same image.
    """
    with dev.transaction(), bench.transaction():
        # The deployment allows a statement 30 s, and the copy of 2 GB takes minutes.
        dev.execute("SET LOCAL statement_timeout = 0")
        bench.execute(
            sql.SQL(
                "CREATE TABLE entries ("
                " chunk_id bigint PRIMARY KEY, thesis_id text NOT NULL, version integer NOT NULL,"
                " source text NOT NULL, vector halfvec({}) NOT NULL)"
            ).format(sql.Literal(DIMENSION))
        )
        with (
            dev.cursor().copy(
                f"COPY (SELECT {COLUMNS} FROM {SOURCE} ORDER BY chunk_id) TO STDOUT (FORMAT BINARY)"
            ) as source,
            bench.cursor().copy(f"COPY entries ({COLUMNS}) FROM STDIN (FORMAT BINARY)") as target,
        ):
            for data in source:
                target.write(data)
        bench.execute("CREATE INDEX entries_version ON entries (thesis_id, version)")
    row = bench.execute("SELECT count(*) FROM entries").fetchone()
    assert row is not None
    return row[0]


def main() -> None:
    with connect_bench() as bench:
        started = time.monotonic()
        if has_entries(bench):
            print("entries exists in bench-db, nothing copied")
        else:
            with connect_dev() as dev:
                count = copy_entries(dev, bench)
            print(f"copied {count} entries in {time.monotonic() - started:.0f} s")
        # Statistics for the planner and a visibility map now, before autovacuum would add
        # them in the middle of a measurement. Also after a run stopped before this line.
        bench.execute("VACUUM ANALYZE entries")
        print(f"statistics ready after {time.monotonic() - started:.0f} s")


if __name__ == "__main__":
    main()
