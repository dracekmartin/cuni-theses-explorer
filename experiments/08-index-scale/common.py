"""Paths, connections and file formats shared by the scripts of experiment 08.

Each script measures one corpus: the vectors of index build 1 with the queries of eval/v1,
or the vectors of the whole university, or a sample of them, with the queries of eval/v3/dev.
A corpus has its own database in bench-db and its own folder in data/08-index-scale/ of the
main checkout. Each search variant writes a TREC run of theses and a results file in the
formats of eval/README.md, and eval/score.py adds the metrics to the results file.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from psycopg import Connection, sql
from psycopg.abc import Buffer
from psycopg.adapt import Loader
from psycopg.pq import Format
from psycopg.rows import TupleRow
from pydantic import SecretStr

from explorer.db.connection import DatabaseConfig, connect
from explorer.deployment import load_deployment

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = "08-index-scale"
DIMENSION = 1024
# The chunks that a search returns per query, as `depth` in config/setups/bge-m3-dense.toml.
DEPTH = 200
# The theses per query in a run, the limit of eval/README.md.
RUN_THESES = 100
HARDWARE = "desktop, Ryzen 5 7600X, PostgreSQL in Docker Desktop with 20 GB for WSL"

BENCH_PASSWORD = SecretStr("bench")
DEV_DEPLOYMENT = REPO_ROOT / "config" / "deployment" / "dev.toml"
UNIVERSITY_DEPLOYMENT = REPO_ROOT / "config" / "deployment" / "full.toml"

Scores = list[tuple[str, float]]


@dataclass(frozen=True, slots=True)
class Corpus:
    """The vectors of one measurement, the database in bench-db and the queries of their search.

    `chunks` is the size of a sample of the whole university, None for all vectors of the
    corpus.
    `folder` is the folder of its data in data/08-index-scale/, empty for v1, whose files
    were there first.
    """

    name: str
    database: str
    eval_version: str
    folder: str
    chunks: int | None
    harvest: Mapping[str, str]
    text_extraction: str


_UNIVERSITY_HARVEST = {"source": "catalog of the whole university, config/deployment/full.toml"}
_UNIVERSITY_EXTRACTION = "explorer-batch over full.toml, vectors from the cluster"
CORPORA = {
    corpus.name: corpus
    for corpus in (
        Corpus(
            "v1",
            "bench",
            "v1",
            "",
            None,
            {"source": "catalog of the development database", "corpus": "eval/v1"},
            "explorer-batch, index build 1",
        ),
        Corpus(
            "university-3m",
            "university_3m",
            "v3/dev",
            "university-3m",
            3_000_000,
            {
                **_UNIVERSITY_HARVEST,
                "corpus": "the targets of eval/v3/dev and random theses, 3,000,000 chunks",
            },
            _UNIVERSITY_EXTRACTION,
        ),
        Corpus(
            "university",
            "university",
            "v3/dev",
            "university",
            None,
            {**_UNIVERSITY_HARVEST, "corpus": "every thesis with a text"},
            _UNIVERSITY_EXTRACTION,
        ),
    )
}


def find_data_folder(corpus: Corpus) -> Path:
    """Return the folder of `corpus` in data/08-index-scale/ of the main checkout.

    The folder is created when missing. A worktree is removed once its branch is merged, and
    the data of a run from it would go with it.
    """
    common = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    folder = Path(common).parent / "data" / EXPERIMENT / corpus.folder
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def bench_database(name: str) -> DatabaseConfig:
    """Return the configuration of database `name` on the server of compose.yaml here."""
    # A build of an index takes minutes to hours, far longer than the 30 s that
    # a deployment allows a statement.
    return DatabaseConfig(
        host="127.0.0.1", port=5434, name=name, user="bench", statement_timeout_seconds=86_400
    )


def connect_bench(corpus: Corpus) -> Connection[TupleRow]:
    """Return a connection to the database of `corpus`, which reads halfvec as numpy."""
    connection = connect(bench_database(corpus.database), BENCH_PASSWORD)
    connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
    row = connection.execute("SELECT 'halfvec'::regtype::oid").fetchone()
    assert row is not None
    connection.adapters.register_loader(row[0], _HalfvecLoader)
    return connection


def connect_dev() -> Connection[TupleRow]:
    """Return a connection to the development database, the password from the environment."""
    return _connect_deployment(DEV_DEPLOYMENT)


def connect_university() -> Connection[TupleRow]:
    """Return a connection to the database of the whole university, the password as above."""
    return _connect_deployment(UNIVERSITY_DEPLOYMENT)


def _connect_deployment(path: Path) -> Connection[TupleRow]:
    deployment = load_deployment(path, os.environ)
    return connect(deployment.config.database, deployment.secrets.database_password)


def has_entries(bench: Connection[TupleRow]) -> bool:
    found = bench.execute("SELECT to_regclass('entries')").fetchone()
    return found is not None and found[0] is not None


def create_entries(bench: Connection[TupleRow]) -> None:
    """Create the table `entries` with the columns of an index build (explorer.indexes.dense)."""
    bench.execute(
        sql.SQL(
            "CREATE TABLE entries ("
            " chunk_id bigint PRIMARY KEY, thesis_id text NOT NULL, version integer NOT NULL,"
            " source text NOT NULL, vector halfvec({}) NOT NULL)"
        ).format(sql.Literal(DIMENSION))
    )


def index_entries(bench: Connection[TupleRow]) -> None:
    """Create the index of `entries` on the thesis and version, which an index build has too."""
    bench.execute("CREATE INDEX entries_version ON entries (thesis_id, version)")


class ThesisNumbers:
    """A number for each thesis id, so that millions of rows keep a number, not a string."""

    def __init__(self) -> None:
        self._numbers: dict[str, int] = {}
        self.theses: list[str] = []

    def number(self, thesis_id: str) -> int:
        number = self._numbers.setdefault(thesis_id, len(self.theses))
        if number == len(self.theses):
            self.theses.append(thesis_id)
        return number


class _HalfvecLoader(Loader):
    format = Format.BINARY

    def load(self, data: Buffer) -> NDArray[np.float16]:
        # The binary form of pgvector: the dimension and an unused field as int16, then each
        # value as a big-endian float16.
        return np.frombuffer(data, dtype=">f2", offset=4).astype(np.float16)


def as_halfvec_text(vector: NDArray[np.float32]) -> str:
    """Return `vector` as pgvector reads it in text, the form explorer.indexes.dense sends."""
    return "[" + ",".join(str(value) for value in vector.tolist()) + "]"


def read_queries(corpus: Corpus) -> list[dict[str, Any]]:
    """Return every query of the evaluation set of `corpus`, in the order of the file."""
    path = REPO_ROOT / "eval" / corpus.eval_version / "queries.jsonl"
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def save_query_vectors(
    corpus: Corpus, query_ids: Sequence[str], vectors: NDArray[np.float32]
) -> None:
    folder = find_data_folder(corpus)
    np.save(folder / "queries.npy", vectors)
    (folder / "queries.json").write_text(json.dumps(list(query_ids)), encoding="utf-8")


def load_query_vectors(corpus: Corpus) -> tuple[list[str], NDArray[np.float32]]:
    """Return the ids and the vectors that encode_queries.py saved.

    The vectors are rounded to float16, as PostgreSQL rounds a query that it reads as halfvec.
    """
    folder = find_data_folder(corpus)
    query_ids: list[str] = json.loads((folder / "queries.json").read_text(encoding="utf-8"))
    vectors = np.load(folder / "queries.npy").astype(np.float16).astype(np.float32)
    return query_ids, vectors


def rank_theses(chunks: Sequence[tuple[str, float]]) -> Scores:
    """Return the `RUN_THESES` best theses of `chunks`, each with the score of its best chunk.

    `chunks` holds the thesis and the score of each chunk, best first. Of equal scores the
    lower thesis id comes first, as in the ranking of theses in explorer.search.candidates.
    """
    theses: dict[str, float] = {}
    for thesis_id, score in chunks:
        theses.setdefault(thesis_id, score)
    ranked = sorted(theses.items(), key=lambda thesis: (-thesis[1], thesis[0]))
    return ranked[:RUN_THESES]


def write_run(corpus: Corpus, setup: str, rankings: Mapping[str, Scores]) -> Path:
    """Write the theses of each query as a TREC run and return its path."""
    path = find_data_folder(corpus) / "runs" / f"{setup}.run"
    path.parent.mkdir(exist_ok=True)
    lines = [
        f"{query_id} Q0 {thesis_id} {rank} {score:.6f} {setup}"
        for query_id, theses in rankings.items()
        for rank, (thesis_id, score) in enumerate(theses, start=1)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def write_results(
    corpus: Corpus,
    setup: str,
    description: str,
    run: Path,
    strategy: Mapping[str, Any],
    cost: Mapping[str, Any],
) -> Path:
    """Write the results file of a variant for eval/score.py and return its path.

    The pipeline is that of the vectors of `corpus`, and only the strategy, the search in the
    index under test, differs between the variants.
    """
    results = {
        "experiment": EXPERIMENT,
        "setup": setup,
        "description": description,
        "run": str(run),
        "pipeline": {
            "harvest": dict(corpus.harvest),
            "text_extraction": {"method": corpus.text_extraction},
            "chunking": {"chunking": "sentences_1000"},
            "embedding": {"model": "BAAI/bge-m3", "index_spec": "chunks-1000.bge-m3"},
            "lexical": None,
            "strategy": {**strategy, "chunk_pool": DEPTH},
            "reranking": None,
            "aggregation": {"method": "best chunk"},
        },
        "cost": {"hardware": HARDWARE, **cost},
    }
    path = find_data_folder(corpus) / "results" / f"{setup}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
