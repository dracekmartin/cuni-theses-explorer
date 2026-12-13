"""Compare the representations of a thesis by the nearest neighbors they give it.

The map, the neighborhood of a thesis and the bridges between faculties all stand on the
10 nearest theses of each thesis. So the comparison counts how many of those 10 each
representation shares with the chunk mean, the cheapest one. Two more numbers say what
the neighbors are like: how many come from the same faculty, a rough sign of the same
topic, and how many are in the same language. Fields differ in how often they write in
English, so a language share above chance is expected, and a share far above it hints
that a representation groups by language and not only by topic. Both shares are set
against chance, the share that random neighbors would give.

The topics of eval/v1 give a direct measure of quality. For every thesis that the LLM
judged relevant to a topic (grade 2), the comparison counts how many of its neighbors are
relevant or partly relevant to the same topic, and how many were judged not relevant. The
judged theses come from the top 10 of 16 search runs, 14 of them over chunks, so
a neighbor that a chunk representation finds has a better chance of carrying a judgment.
The share of unjudged neighbors shows how large that advantage can be.

The numbers go to data/06-maps/neighbor-comparison.json, and three examples with the
titles of the neighbors to data/06-maps/neighbor-examples.md.

Run from the repository root after thesis_vectors.py and chunk_pairs.py:

    uv run python experiments/06-maps/compare_neighbors.py
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from common import REPO_ROOT, WORK_DIR, Neighbors, Thesis, graph_file, load_graph, read_theses

QRELS = REPO_ROOT / "eval" / "v1" / "qrels.txt"
K = 10
BASELINE = "chunk-mean"
REPRESENTATIONS = ("chunk-mean", "title-abstract", "chunk-pairs", "chunk-pairs-raw")
EXAMPLES = 3
SEED = 6
BOOTSTRAP_ROUNDS = 10_000
# Each representation against the baseline, and the two chunk pair variants against each other.
DIFFERENCES = (
    ("title-abstract", BASELINE),
    ("chunk-pairs-raw", BASELINE),
    ("chunk-pairs", BASELINE),
    ("chunk-pairs", "chunk-pairs-raw"),
)

type Shares = npt.NDArray[np.float64]


def shared_share(first: Neighbors, second: Neighbors) -> Shares:
    """Return, for each thesis, the share of its neighbors that both lists hold."""
    k = first.shape[1]
    shared = [len(set(a.tolist()) & set(b.tolist())) for a, b in zip(first, second, strict=True)]
    return np.array(shared, dtype=np.float64) / k


def same_value_share(neighbors: Neighbors, values: Sequence[Any]) -> Shares:
    """Return, for each thesis, the share of its neighbors with the same value as the thesis."""
    labels = np.array([str(value) for value in values])
    return (labels[neighbors] == labels[:, None]).mean(axis=1)


def chance_share(values: Sequence[Any]) -> float:
    """Return the share of same values that random neighbors would give on average."""
    counts = Counter(str(value) for value in values)
    total = len(values)
    return sum((count / total) ** 2 for count in counts.values())


def read_topic_grades(path: Path = QRELS) -> dict[str, dict[str, int]]:
    """Return the grade of each judged thesis per topic.

    Each topic has a Czech and an English wording (`topic-01-cs`, `topic-01-en`) with the
    same judgments, so the two count as one topic.
    """
    grades: dict[str, dict[str, int]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        query, _, thesis_id, grade = line.split()
        if query.startswith("topic-"):
            topic = query.rsplit("-", 1)[0]
            judged = grades.setdefault(topic, {})
            judged[thesis_id] = max(int(grade), judged.get(thesis_id, 0))
    return grades


def count_topic_neighbors(
    neighbors: Neighbors, ids: list[str], grades: dict[str, dict[str, int]]
) -> npt.NDArray[np.int64]:
    """Return one row per topic, in the sorted order of the topic names, with neighbor counts.

    A row counts the neighbors of the relevant theses of its topic, in three columns:
    judged relevant or partly relevant, judged not relevant, and not judged. A topic
    without a relevant thesis in the map has a row of zeros.
    """
    row_of = {thesis_id: row for row, thesis_id in enumerate(ids)}
    counts = np.zeros((len(grades), 3), dtype=np.int64)
    for topic, judged in enumerate(grades[name] for name in sorted(grades)):
        for thesis_id, grade in judged.items():
            if grade < 2 or thesis_id not in row_of:
                continue
            for neighbor in neighbors[row_of[thesis_id]].tolist():
                found = judged.get(ids[neighbor])
                counts[topic, 2 if found is None else 0 if found else 1] += 1
    return counts


def topic_shares(counts: npt.NDArray[np.int64]) -> dict[str, Any]:
    """Return the shares of relevant, not relevant and unjudged neighbors over all topics."""
    totals = counts.sum(axis=0)
    shares = {
        kind: round(float(total / totals.sum()), 3)
        for kind, total in zip(("relevant", "not relevant", "unjudged"), totals, strict=True)
    }
    return {"anchors": int(totals.sum()) // K} | shares


def bootstrap_difference(
    first: npt.NDArray[np.int64], second: npt.NDArray[np.int64]
) -> dict[str, float]:
    """Return the difference of the shares of relevant neighbors with a 95% interval.

    The anchors of one topic are not independent, so the bootstrap draws whole topics. It
    draws only topics with a relevant thesis in the map, the same in both arrays.
    """
    with_anchors = first.sum(axis=1) > 0
    first, second = first[with_anchors], second[with_anchors]
    rng = np.random.default_rng(SEED)
    drawn = rng.integers(0, len(first), size=(BOOTSTRAP_ROUNDS, len(first)))

    def relevant_share(counts: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
        sampled = counts[drawn]
        return sampled[:, :, 0].sum(axis=1) / sampled.sum(axis=(1, 2))

    differences = relevant_share(first) - relevant_share(second)
    whole = first[:, 0].sum() / first.sum() - second[:, 0].sum() / second.sum()
    low, high = np.percentile(differences, [2.5, 97.5])
    return {
        "difference": round(float(whole), 3),
        "low": round(float(low), 3),
        "high": round(float(high), 3),
    }


def language_group(thesis: Thesis) -> str:
    return thesis.language if thesis.language in ("cs", "en") else "other"


def thesis_groups(theses: list[Thesis]) -> dict[str, npt.NDArray[np.bool_]]:
    """Return the groups that may share fewer neighbors: by abstract and by language."""
    groups = {
        "all": np.ones(len(theses), dtype=bool),
        "with abstract": np.array([bool(thesis.abstract) for thesis in theses]),
        "without abstract": np.array([not thesis.abstract for thesis in theses]),
    }
    for language in ("cs", "en", "other"):
        groups[f"language {language}"] = np.array(
            [language_group(thesis) == language for thesis in theses]
        )
    return groups


def compare(theses: list[Thesis], neighbors: dict[str, Neighbors]) -> dict[str, Any]:
    """Return per representation the shared neighbors, the two shares and the topic shares."""
    groups = thesis_groups(theses)
    ids = [thesis.thesis_id for thesis in theses]
    grades = read_topic_grades()
    faculties = [thesis.faculty for thesis in theses]
    languages = [thesis.language for thesis in theses]
    result: dict[str, Any] = {
        "k": K,
        "theses": len(theses),
        "group sizes": {name: int(mask.sum()) for name, mask in groups.items()},
        "chance": {
            "same faculty": round(chance_share(faculties), 3),
            "same language": round(chance_share(languages), 3),
        },
    }
    topic_counts = {
        name: count_topic_neighbors(found, ids, grades) for name, found in neighbors.items()
    }
    for name, found in neighbors.items():
        shared = shared_share(found, neighbors[BASELINE])
        result[name] = {
            f"shared with {BASELINE}": {
                group: round(float(shared[mask].mean()), 3) for group, mask in groups.items()
            },
            "shared with": {
                other: round(float(shared_share(found, theirs).mean()), 3)
                for other, theirs in neighbors.items()
                if other != name
            },
            "same faculty": round(float(same_value_share(found, faculties).mean()), 3),
            "same language": round(float(same_value_share(found, languages).mean()), 3),
            "topics": topic_shares(topic_counts[name]),
        }
    result["relevant share differences"] = {
        f"{first} - {second}": bootstrap_difference(topic_counts[first], topic_counts[second])
        for first, second in DIFFERENCES
        if first in topic_counts and second in topic_counts
    }
    return result


def write_examples(theses: list[Thesis], neighbors: dict[str, Neighbors]) -> str:
    """Return Markdown with the neighbors of a few random theses that have an abstract."""
    candidates = [row for row, thesis in enumerate(theses) if thesis.abstract]
    lines = [
        "# Neighbors of three random theses",
        "",
        "A neighbor that every representation gives is marked *all*.",
        "",
    ]
    for row in random.Random(SEED).sample(candidates, EXAMPLES):
        thesis = theses[row]
        lines += [f"## {thesis.title} ({thesis.faculty}, {thesis.year})", ""]
        in_all = set.intersection(*(set(found[row].tolist()) for found in neighbors.values()))
        for name, found in neighbors.items():
            lines += [f"{name}:", ""]
            for neighbor in found[row].tolist():
                mark = " *all*" if neighbor in in_all else ""
                lines.append(f"- {theses[neighbor].title} ({theses[neighbor].faculty}){mark}")
            lines.append("")
    return "\n".join(lines)


def main() -> int:
    theses = read_theses()
    ids = [thesis.thesis_id for thesis in theses]
    neighbors = {
        name: load_graph(name, ids)[0][:, :K]
        for name in REPRESENTATIONS
        if graph_file(name).exists()
    }
    if BASELINE not in neighbors:
        print(f"no graph of {BASELINE}, run thesis_vectors.py first", file=sys.stderr)
        return 1
    result = compare(theses, neighbors)
    (WORK_DIR / "neighbor-comparison.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    (WORK_DIR / "neighbor-examples.md").write_text(
        write_examples(theses, neighbors), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
