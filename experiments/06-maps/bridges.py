"""Find where the faculties meet in the neighbor graph, and explain one edge between each two.

An edge joins two theses when one is among the 10 nearest of the other by `chunk-mean`.
The page shows a matrix of the faculties with the count of edges between each two. Its
color compares the count with the one expected if the edges between faculties were
joined at random, each faculty keeping its own number of them. So the color says which
faculties meet more or less often than their numbers of such edges alone would say.

A click on a cell shows the pairs of map topics that its edges join, and one edge of the
cell explained as in explain_edges.py. That edge comes from the most common topic pair,
with the similarity closest to the median of the cell. The most similar edges may join a
copy or two theses of one author, so no edge is chosen for being the most similar and the
page lists the edges in an order unrelated to similarity.

Run from the repository root after topic_map.py and chunk_pairs.py, with the password of
the dev database in EXPLORER_DATABASE_PASSWORD and EINFRA_API_KEY in .env:

    uv run python experiments/06-maps/bridges.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from chunk_pairs import load_chunk_vectors
from common import WORK_DIR, Neighbors, Similarities, Thesis, load_graph, read_theses
from explain_edges import PAIRS, explain, load_or_build, pair_edges, summarize
from llm import MODEL
from neighborhood import thesis_row, topic_names
from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
from scipy.spatial.distance import squareform

REPRESENTATION = "chunk-mean"
K = 10
GROUPS_SHOWN = 8
EDGES_SHOWN = 10
SHORT_NAMES = {
    "1. lékařská fakulta": "1. LF",
    "2. lékařská fakulta": "2. LF",
    "3. lékařská fakulta": "3. LF",
    "Lékařská fakulta v Hradci Králové": "LF HK",
    "Lékařská fakulta v Plzni": "LF P",
    "Farmaceutická fakulta v Hradci Králové": "FaF",
    "Přírodovědecká fakulta": "PřF",
    "Matematicko-fyzikální fakulta": "MFF",
    "Filozofická fakulta": "FF",
    "Fakulta humanitních studií": "FHS",
    "Fakulta sociálních věd": "FSV",
    "Právnická fakulta": "PF",
    "Pedagogická fakulta": "PedF",
    "Fakulta tělesné výchovy a sportu": "FTVS",
    "Evangelická teologická fakulta": "ETF",
    "Katolická teologická fakulta": "KTF",
    "Husitská teologická fakulta": "HTF",
}
PAIRS_FILE = WORK_DIR / "bridge-pairs.json"
BRIDGES_FILE = WORK_DIR / "bridges.json"
TEMPLATE = Path(__file__).with_name("bridges_template.html")
PAGE_FILE = WORK_DIR / "bridges.html"

type Counts = npt.NDArray[np.float64]
type Cell = tuple[int, int]


class Edge(NamedTuple):
    a: int
    b: int
    similarity: float


type Group = tuple[str | None, str | None, list[Edge]]


def graph_edges(neighbors: Neighbors, similarities: Similarities) -> list[Edge]:
    """Return each edge among the `K` nearest once."""
    found: dict[tuple[int, int], Edge] = {}
    for a in range(len(neighbors)):
        for rank in range(K):
            b = int(neighbors[a, rank])
            key = (min(a, b), max(a, b))
            if key not in found:
                found[key] = Edge(*key, float(similarities[a, rank]))
    return list(found.values())


def cell_edges(faculty: list[int], edges: list[Edge]) -> dict[Cell, list[Edge]]:
    """Return the edges between two faculties by the positions of both, `a` at the first one.

    A thesis without a faculty has position -1 and stays out.
    """
    cells: dict[Cell, list[Edge]] = defaultdict(list)
    for edge in edges:
        i, j = faculty[edge.a], faculty[edge.b]
        if i == j or i < 0 or j < 0:
            continue
        if i > j:
            edge = Edge(edge.b, edge.a, edge.similarity)
            i, j = j, i
        cells[(i, j)].append(edge)
    return cells


def count_matrix(cells: dict[Cell, list[Edge]], size: int) -> Counts:
    counts = np.zeros((size, size))
    for (i, j), edges in cells.items():
        counts[i, j] = counts[j, i] = len(edges)
    return counts


def expected_counts(counts: Counts) -> Counts:
    """Return the edges expected between two faculties if the edges between faculties were random.

    Each faculty keeps its own number of edges to other faculties, and no edge joins a
    faculty to itself. Each faculty gets a weight such that its weight times the sum of the
    other weights is its number, and a pair expects the product of its two weights. The
    weights come from a damped iteration, because the plain one swings between two states.
    """
    ends = counts.sum(axis=1)
    weights = ends / np.sqrt(ends.sum())
    for _ in range(1000):
        fitted = np.sqrt(weights * ends / (weights.sum() - weights))
        if np.abs(fitted - weights).max() < 1e-9:
            break
        weights = fitted
    expected = np.outer(weights, weights)
    np.fill_diagonal(expected, 0)
    return expected


def faculty_order(counts: Counts) -> list[int]:
    """Return the faculties in an order that puts the ones that meet often next to each other."""
    expected = expected_counts(counts)
    closeness = np.log1p(np.divide(counts, expected, out=np.zeros_like(counts), where=expected > 0))
    distance = closeness.max() - closeness
    np.fill_diagonal(distance, 0)
    condensed = squareform(distance, checks=False)
    return leaves_list(optimal_leaf_ordering(linkage(condensed, "average"), condensed)).tolist()


def topic_groups(edges: list[Edge], topics: list[str | None]) -> list[Group]:
    """Return the edges grouped by the map topics of their ends, the largest group first."""
    groups: dict[tuple[str | None, str | None], list[Edge]] = defaultdict(list)
    for edge in edges:
        groups[(topics[edge.a], topics[edge.b])].append(edge)
    return sorted(
        ((a, b, members) for (a, b), members in groups.items()),
        key=lambda group: (-len(group[2]), group[0] or "", group[1] or ""),
    )


def representative(groups: list[Group]) -> Edge:
    """Return the edge of the largest group whose similarity is closest to the median of the cell.

    A thesis that clustering left without a topic says nothing about where the faculties
    meet, so the group comes from edges with a topic at both ends when there are some. The
    median comes from the whole cell, because the edges within one topic are more similar
    than those of the cell, and of two edges equally close to it the less similar one wins.
    """
    median = float(np.median([edge.similarity for group in groups for edge in group[2]]))
    named = [group for group in groups if group[0] and group[1]]
    return min(
        (named or groups)[0][2],
        key=lambda edge: (abs(edge.similarity - median), edge.similarity, edge.a, edge.b),
    )


def arrange_faculties(theses: list[Thesis], edges: list[Edge]) -> list[str]:
    """Return the names of the faculties in the order of the matrix."""
    names = sorted({thesis.faculty for thesis in theses if thesis.faculty})
    position = {name: i for i, name in enumerate(names)}
    faculty = [position.get(thesis.faculty or "", -1) for thesis in theses]
    counts = count_matrix(cell_edges(faculty, edges), len(names))
    return [names[i] for i in faculty_order(counts)]


def explain_cells(
    ids: list[str], groups: dict[Cell, list[Group]], names: list[str]
) -> dict[Cell, dict[str, Any]]:
    """Return one explained edge of each cell, from cache files where they are up to date."""
    cells = sorted(groups)
    chosen = [representative(groups[cell])._asdict() for cell in cells]
    for edge in chosen:
        edge["similarity"] = round(edge["similarity"], 4)
    key = {"pairs": PAIRS, "edges": [[ids[edge["a"]], ids[edge["b"]]] for edge in chosen]}
    edges = load_or_build(PAIRS_FILE, key, lambda: pair_edges(ids, load_chunk_vectors(ids), chosen))
    explain(edges)
    output = {
        "model": MODEL,
        "representation": REPRESENTATION,
        "k": K,
        "summary": summarize(edges),
        "edges": [
            {**edge, "faculties": [names[i], names[j]]}
            for edge, (i, j) in zip(edges, cells, strict=True)
        ],
    }
    BRIDGES_FILE.write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(output["summary"], indent=2))
    return dict(zip(cells, edges, strict=True))


def within_shares(faculty: list[int], edges: list[Edge], counts: Counts) -> list[float]:
    """Return the share of the edge ends of each faculty that stay inside it."""
    inside = np.zeros(len(counts))
    for edge in edges:
        if faculty[edge.a] == faculty[edge.b] and faculty[edge.a] >= 0:
            inside[faculty[edge.a]] += 2
    return np.round(inside / (inside + counts.sum(axis=1)), 3).tolist()


def cell_data(
    groups: list[Group], explained: dict[str, Any], row_of: dict[str, int]
) -> dict[str, Any]:
    return {
        "groups": [
            [a, b, len(members), [[edge.a, edge.b] for edge in sorted(members)[:EDGES_SHOWN]]]
            for a, b, members in groups[:GROUPS_SHOWN]
        ],
        "group_count": len(groups),
        "explained": {**explained, "a": row_of[explained["a"]], "b": row_of[explained["b"]]},
    }


def page_data(theses: list[Thesis], edges: list[Edge], names: list[str]) -> dict[str, Any]:
    ids = [thesis.thesis_id for thesis in theses]
    row_of = {thesis_id: row for row, thesis_id in enumerate(ids)}
    position = {name: i for i, name in enumerate(names)}
    faculty = [position.get(thesis.faculty or "", -1) for thesis in theses]
    cells = cell_edges(faculty, edges)
    topics = topic_names(ids)
    groups = {cell: topic_groups(members, topics) for cell, members in cells.items()}
    explained = explain_cells(ids, groups, names)
    counts = count_matrix(cells, len(names))
    sizes = np.bincount([i for i in faculty if i >= 0], minlength=len(names)).tolist()
    shares = within_shares(faculty, edges, counts)
    return {
        "faculties": [
            [SHORT_NAMES.get(name, name), name, sizes[i], shares[i]] for i, name in enumerate(names)
        ],
        "counts": counts.astype(int).tolist(),
        "expected": np.round(expected_counts(counts), 1).tolist(),
        "cells": {
            f"{i}|{j}": cell_data(groups[(i, j)], explained[(i, j)], row_of)
            for i, j in sorted(cells)
        },
        "theses": [thesis_row(thesis, topic) for thesis, topic in zip(theses, topics, strict=True)],
        "model": MODEL,
        "k": K,
    }


def main() -> int:
    theses = read_theses()
    neighbors, similarities = load_graph(REPRESENTATION, [thesis.thesis_id for thesis in theses])
    edges = graph_edges(neighbors, similarities)
    data = page_data(theses, edges, arrange_faculties(theses, edges))
    # A "<" can stand only inside a JSON string, and as an escape it cannot start "</script"
    # or "<!--", which would change where the HTML parser ends the script element.
    inserted = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    page = TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", inserted)
    PAGE_FILE.write_bytes(page.encode("utf-8"))
    print(f"{PAGE_FILE} ({len(page.encode('utf-8')) / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
