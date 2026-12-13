"""Paths, connections and file formats shared by the scripts of experiment 08.

The scripts read the queries of eval/v1 and write into data/08-index-scale/ of the main
checkout. Each search variant writes a TREC run of theses and a results file in the formats
of eval/README.md, and eval/score.py adds the metrics to the results file.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from psycopg import Connection
from psycopg.abc import Buffer
from psycopg.adapt import Loader
from psycopg.pq import Format
from psycopg.rows import TupleRow
from pydantic import SecretStr

from explorer.db.connection import DatabaseConfig, connect
from explorer.deployment import load_deployment

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = "08-index-scale"
EVAL_VERSION = "v1"
DIMENSION = 1024
# The chunks that a search returns per query, as `depth` in config/setups/bge-m3-dense.toml.
DEPTH = 200
# The theses per query in a run, the limit of eval/README.md.
RUN_THESES = 100
HARDWARE = "desktop, Ryzen 5 7600X, PostgreSQL in Docker Desktop with 20 GB for WSL"

# The database of compose.yaml in this folder. A build of an index takes minutes to hours,
# far longer than the 30 s that a deployment allows a statement.
BENCH_DATABASE = DatabaseConfig(
    host="127.0.0.1", port=5434, name="bench", user="bench", statement_timeout_seconds=86_400
)
BENCH_PASSWORD = SecretStr("bench")
DEV_DEPLOYMENT = REPO_ROOT / "config" / "deployment" / "dev.toml"

Scores = list[tuple[str, float]]


def find_data_folder() -> Path:
    """Return data/08-index-scale/ of the main checkout, created when missing.

    A worktree is removed once its branch is merged, and the data of a run from it would go
    with it.
    """
    common = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    folder = Path(common).parent / "data" / EXPERIMENT
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def connect_bench() -> Connection[TupleRow]:
    """Return a connection to the database of compose.yaml here, which reads halfvec as numpy."""
    connection = connect(BENCH_DATABASE, BENCH_PASSWORD)
    connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
    row = connection.execute("SELECT 'halfvec'::regtype::oid").fetchone()
    assert row is not None
    connection.adapters.register_loader(row[0], _HalfvecLoader)
    return connection


def connect_dev() -> Connection[TupleRow]:
    """Return a connection to the development database, the password from the environment."""
    deployment = load_deployment(DEV_DEPLOYMENT, os.environ)
    return connect(deployment.config.database, deployment.secrets.database_password)


class _HalfvecLoader(Loader):
    format = Format.BINARY

    def load(self, data: Buffer) -> NDArray[np.float16]:
        # The binary form of pgvector: the dimension and an unused field as int16, then each
        # value as a big-endian float16.
        return np.frombuffer(data, dtype=">f2", offset=4).astype(np.float16)


def as_halfvec_text(vector: NDArray[np.float32]) -> str:
    """Return `vector` as pgvector reads it in text, the form explorer.indexes.dense sends."""
    return "[" + ",".join(str(value) for value in vector.tolist()) + "]"


def read_queries() -> list[tuple[str, str]]:
    """Return the id and the text of every query of eval/v1, in the order of the file."""
    path = REPO_ROOT / "eval" / EVAL_VERSION / "queries.jsonl"
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    return [(row["id"], row["text"]) for row in rows]


def save_query_vectors(query_ids: Sequence[str], vectors: NDArray[np.float32]) -> None:
    folder = find_data_folder()
    np.save(folder / "queries.npy", vectors)
    (folder / "queries.json").write_text(json.dumps(list(query_ids)), encoding="utf-8")


def load_query_vectors() -> tuple[list[str], NDArray[np.float32]]:
    """Return the ids and the vectors that encode_queries.py saved.

    The vectors are rounded to float16, as PostgreSQL rounds a query that it reads as halfvec.
    """
    folder = find_data_folder()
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


def write_run(setup: str, rankings: Mapping[str, Scores]) -> Path:
    """Write the theses of each query as a TREC run and return its path."""
    path = find_data_folder() / "runs" / f"{setup}.run"
    path.parent.mkdir(exist_ok=True)
    lines = [
        f"{query_id} Q0 {thesis_id} {rank} {score:.6f} {setup}"
        for query_id, theses in rankings.items()
        for rank, (thesis_id, score) in enumerate(theses, start=1)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def write_results(
    setup: str, description: str, run: Path, strategy: Mapping[str, Any], cost: Mapping[str, Any]
) -> Path:
    """Write the results file of a variant for eval/score.py and return its path.

    The pipeline is that of index build 1 in the development database, and only the
    strategy, the search in the index under test, differs between the variants.
    """
    results = {
        "experiment": EXPERIMENT,
        "setup": setup,
        "description": description,
        "run": str(run),
        "pipeline": {
            "harvest": {"source": "catalog of the development database", "corpus": "eval/v1"},
            "text_extraction": {"method": "explorer-batch, index build 1"},
            "chunking": {"chunking": "sentences_1000"},
            "embedding": {"model": "BAAI/bge-m3", "index_spec": "chunks-1000.bge-m3"},
            "lexical": None,
            "strategy": {**strategy, "chunk_pool": DEPTH},
            "reranking": None,
            "aggregation": {"method": "best chunk"},
        },
        "cost": {"hardware": HARDWARE, **cost},
    }
    path = find_data_folder() / "results" / f"{setup}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
