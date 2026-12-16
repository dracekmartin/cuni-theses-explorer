"""A sample of the known-item queries of evaluation version v3 where a run misses the first
place, with the theses that it ranks above the target, for reading by hand.

The score of a known-item query counts only its one target, so a thesis above the target is
a miss even when it answers the query just as well. The sample shows how often that happens:
for each query type it draws the same number of misses, and for each miss it writes the
target and the theses on the first places above it, with the fields that a reader needs to
judge them. The output holds the names of authors, so it stays in data/.

Usage: EVAL_VERSION=v3 python sample_misses.py --run <TREC run> [--per-type 6] [--above 3]
The password of the database comes from EXPLORER_DATABASE_PASSWORD.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from catalog_v3 import iter_catalog, load_full_deployment
from common import DATA_DIR, EVAL_DIR, require_version, shown
from groups import first_author, normalize

TYPES = ("title", "about-short", "about-sentence", "detail", "exact")
SEED = 20261215
OUTPUT_PATH = DATA_DIR / "misses" / "sample.json"
FIELDS = ("title", "faculty", "department", "year", "thesis_type", "abstract_cs", "abstract_en")


def read_queries() -> list[dict[str, Any]]:
    with (EVAL_DIR / "dev" / "queries.jsonl").open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def read_run(path: Path) -> dict[str, list[str]]:
    """The handles of each query in the order of the rank column."""
    ranked: dict[str, list[tuple[int, str]]] = {}
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            query, _, handle, rank, *_ = line.split()
            ranked.setdefault(query, []).append((int(rank), handle))
    return {query: [handle for _, handle in sorted(rows)] for query, rows in ranked.items()}


def target_rank(ranking: list[str], target: str) -> int | None:
    return ranking.index(target) + 1 if target in ranking else None


def draw_misses(
    queries: list[dict[str, Any]], run: dict[str, list[str]], per_type: int
) -> list[dict[str, Any]]:
    """`per_type` queries of each type whose target is not first, drawn with a fixed seed."""
    rng = random.Random(SEED)
    drawn: list[dict[str, Any]] = []
    for kind in TYPES:
        misses = [
            query
            for query in queries
            if query["type"] == kind and target_rank(run.get(query["id"], []), query["target"]) != 1
        ]
        drawn.extend(rng.sample(sorted(misses, key=lambda query: query["id"]), per_type))
    return drawn


def describe(entry: dict[str, Any]) -> dict[str, Any]:
    return {"handle": entry["handle"], "author": first_author(entry)} | {
        name: entry.get(name) for name in FIELDS
    }


def build_sample(
    drawn: list[dict[str, Any]],
    run: dict[str, list[str]],
    above: int,
    catalog: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    sample: list[dict[str, Any]] = []
    for query in drawn:
        ranking = run.get(query["id"], [])
        rank = target_rank(ranking, query["target"])
        shown_above = ranking[: min(above, (rank or above + 1) - 1)]
        target = describe(catalog[query["target"]])
        theses = []
        for place, handle in enumerate(shown_above, start=1):
            thesis = describe(catalog[handle])
            same = normalize(thesis["author"]) == normalize(target["author"])
            theses.append({"rank": place, "same_author": same} | thesis)
        sample.append(
            {key: query[key] for key in ("id", "type", "lang", "text")}
            | {"target_rank": rank, "target": target, "above": theses}
        )
    return sample


def main() -> None:
    require_version("v3")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--per-type", type=int, default=6)
    parser.add_argument("--above", type=int, default=3)
    args = parser.parse_args()

    queries = read_queries()
    run = read_run(args.run)
    drawn = draw_misses(queries, run, args.per_type)
    handles = {query["target"] for query in drawn}
    for query in drawn:
        handles.update(run.get(query["id"], [])[: args.above])
    catalog = {entry["handle"]: entry for entry in iter_catalog(load_full_deployment(), handles)}
    sample = build_sample(drawn, run, args.above, catalog)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(sample, ensure_ascii=False, indent=1), encoding="utf-8")
    misses = Counter(
        query["type"]
        for query in queries
        if target_rank(run.get(query["id"], []), query["target"]) != 1
    )
    print(f"misses by type: {dict(misses)}")
    print(f"{len(sample)} queries, {len(handles)} theses, written to {shown(OUTPUT_PATH)}")


if __name__ == "__main__":
    main()
