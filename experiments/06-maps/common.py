"""Shared paths, the theses of the map, and the stored thesis vectors and neighbor graphs.

The map shows only theses with public text: their vectors and the explanations of their
neighbors come from that text, and a locked text must not leak through them. Every script
therefore starts from the public theses of v1 that have chunks in index build 1 of the dev
database.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from explorer.db.connection import connect
from explorer.deployment import load_deployment

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = "06-maps"
WORK_DIR = REPO_ROOT / "data" / EXPERIMENT
THESES_FILE = WORK_DIR / "theses.jsonl"
DEV_DEPLOYMENT = REPO_ROOT / "config" / "deployment" / "dev.toml"

# Neighbors kept per thesis. The comparison reads the first 10, UMAP reads 15 by default,
# and 30 leave room to try more without building a graph again.
GRAPH_K = 30

type Matrix = npt.NDArray[np.float32]
type Neighbors = npt.NDArray[np.int64]
type Similarities = npt.NDArray[np.float32]

# The current public version of each thesis of v1 that has chunks in index build 1.
_THESES_SQL = """
SELECT i.thesis_id, i.version, v.title, v.title_language, v.faculty, v.year,
       v.thesis_type, v.metadata
FROM index_1.versions i
JOIN catalog.theses t ON t.id = i.thesis_id AND t.current_version = i.version
JOIN catalog.versions v ON v.thesis_id = i.thesis_id AND v.version = i.version
WHERE i.chunks > 0 AND t.status = 'public'
ORDER BY i.thesis_id
"""


def join_current_public(alias: str) -> str:
    """Return the SQL join that keeps the rows of `alias` of the current public version of a thesis.

    Index build 1 and the chunks can hold an older version of a thesis next to the current
    one, and only the current public version belongs to the map.
    """
    return (
        f"JOIN catalog.theses t ON t.id = {alias}.thesis_id"
        f" AND t.current_version = {alias}.version AND t.status = 'public'"
    )


# The chunk vectors of the map.
MAP_ENTRIES_SQL = f"FROM index_1.entries e {join_current_public('e')}"


@dataclass(frozen=True)
class Thesis:
    """The fields of a thesis that the map shows or filters by, without the names of people."""

    thesis_id: str
    version: int
    title: str
    language: str | None
    faculty: str | None
    year: int | None
    thesis_type: str | None
    url: str | None
    # The abstract in the language of the thesis, else the Czech one, else the English one.
    abstract: str | None


def connect_dev() -> Any:
    """Return a connection to the dev database, with the password from the environment."""
    deployment = load_deployment(DEV_DEPLOYMENT, os.environ)
    return connect(deployment.config.database, deployment.secrets.database_password)


def find_map_theses(connection: Any) -> list[Thesis]:
    """Return the theses of the map, ordered by id."""
    rows = connection.execute(_THESES_SQL).fetchall()
    return [_thesis_from_row(row) for row in rows]


def _thesis_from_row(row: tuple[Any, ...]) -> Thesis:
    thesis_id, version, title, language, faculty, year, thesis_type, metadata = row
    # Each metadata entry is [field, value, language], the language as "cs_CZ" or null.
    abstracts: dict[str, str] = {}
    url = None
    for field, value, value_language in metadata:
        if field == "dc.description.abstract" and value_language:
            abstracts.setdefault(value_language[:2], value)
        elif field == "dc.identifier.uri" and url is None:
            url = value
    return Thesis(
        thesis_id=thesis_id,
        version=version,
        title=title,
        language=language,
        faculty=faculty,
        year=year,
        thesis_type=thesis_type,
        url=url,
        abstract=choose_abstract(abstracts, language),
    )


def choose_abstract(abstracts: dict[str, str], language: str | None) -> str | None:
    """Return the abstract in `language`, else the Czech one, else the English one."""
    for wanted in (language, "cs", "en"):
        if wanted and abstracts.get(wanted):
            return abstracts[wanted]
    return None


def write_theses(theses: list[Thesis], path: Path = THESES_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for thesis in theses:
            out.write(json.dumps(asdict(thesis), ensure_ascii=False) + "\n")


def read_theses(path: Path = THESES_FILE) -> list[Thesis]:
    with path.open(encoding="utf-8") as lines:
        return [Thesis(**json.loads(line)) for line in lines if line.strip()]


def vectors_file(representation: str) -> Path:
    """Return the file of the thesis vectors of one representation, such as `chunk-mean`."""
    return WORK_DIR / f"vectors-{representation}.npz"


def save_vectors(representation: str, ids: list[str], vectors: Matrix) -> Path:
    path = vectors_file(representation)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, ids=np.array(ids), vectors=vectors)
    return path


def load_vectors(representation: str, ids: list[str]) -> Matrix:
    """Return the stored vectors of `representation`, one row per id of `ids`.

    Raises:
        ValueError: the file holds other theses or another order, because theses.jsonl
            changed after the vectors were built.
    """
    with np.load(vectors_file(representation)) as stored:
        _check_ids(representation, stored["ids"], ids)
        vectors: Matrix = stored["vectors"]
    return vectors


def normalize_rows(vectors: Matrix) -> Matrix:
    """Return the rows scaled to norm 1, so that a dot product is the cosine similarity."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / norms).astype(np.float32)


def find_nearest(vectors: Matrix, k: int = GRAPH_K) -> tuple[Neighbors, Similarities]:
    """Return the row numbers of the `k` most similar other rows of each row and their cosines.

    The rows are of norm 1, and the search is exact: the map is small enough for one
    matrix of all similarities. The best neighbor comes first.
    """
    similarities = vectors @ vectors.T
    np.fill_diagonal(similarities, -np.inf)
    top = np.argpartition(-similarities, k, axis=1)[:, :k]
    rows = np.arange(len(vectors))[:, None]
    order = np.argsort(-similarities[rows, top], axis=1)
    neighbors = top[rows, order]
    return neighbors, similarities[rows, neighbors].astype(np.float32)


def graph_file(representation: str) -> Path:
    """Return the file of the neighbor graph of one representation."""
    return WORK_DIR / f"neighbors-{representation}.npz"


def save_graph(
    representation: str,
    ids: list[str],
    neighbors: Neighbors,
    similarities: Similarities,
    extra: dict[str, npt.NDArray[Any]] | None = None,
) -> Path:
    """Store the `GRAPH_K` best neighbors of each thesis, as row numbers into `ids`.

    `extra` holds more arrays of the representation, such as the chunk pairs of each edge.
    """
    path = graph_file(representation)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"neighbors": neighbors, "similarities": similarities, **(extra or {})}
    np.savez(path, ids=np.array(ids), **arrays)
    return path


def load_graph(representation: str, ids: list[str]) -> tuple[Neighbors, Similarities]:
    """Return the neighbors and similarities that `save_graph` stored for `ids`.

    Raises:
        ValueError: the graph holds other theses or another order.
    """
    with np.load(graph_file(representation)) as stored:
        _check_ids(representation, stored["ids"], ids)
        return stored["neighbors"], stored["similarities"]


def _check_ids(representation: str, stored: npt.NDArray[np.str_], ids: list[str]) -> None:
    if stored.tolist() != ids:
        raise ValueError(f"{representation}: built for other theses, build it again")
