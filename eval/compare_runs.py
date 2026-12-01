"""Compare two runs on one version of the evaluation set and print the result as JSON.

Gives the p-value of the paired randomization test for MRR@10 over the known-item queries
and for nDCG@10 over the judged topics, with `significant` true where compare.py marks the
difference in its table. It also gives the mean rank-biased overlap (p = 0.9, depth 10) of
the two rankings of each query, over the queries where both runs found something. The
values are not rounded, so a p-value just below 0.05 stays below it. The regression of
a search setup in explorer-eval reads this output.

The script stops when the version has a query type that score.py does not count yet, such
as `exact` in v2, or when a run holds no query of the version. Relative paths count from the
root of the repository, as in score.py.

Usage:
    python eval/compare_runs.py --version v1 data/runs/05-search-v1/bge-m3-semantic.run \\
        data/runs/explorer-eval/v1/bge-m3-dense.run
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from compare import SIGNIFICANCE
from metrics import randomization_test, rbo
from score import (
    KNOWN_ITEM_TYPES,
    REPO_ROOT,
    judged_topics,
    load_qrels,
    load_queries,
    load_run,
    per_query,
)

PerQuery = dict[str, dict[str, float | None]]
Run = dict[str, list[str]]

# score.py takes every query that is not known-item for a topic.
TOPIC_TYPES = ("topic",)


def run_randomization_test(
    first: PerQuery, second: PerQuery, ids: list[str], name: str
) -> dict[str, Any]:
    """p-value of the randomization test of a metric, whether compare.py marks it, its queries.

    A value that is not defined counts as 0, as in compare.py.
    """
    p = randomization_test(
        [float(first[query_id][name] or 0.0) for query_id in ids],
        [float(second[query_id][name] or 0.0) for query_id in ids],
    )
    return {"p": p, "significant": p < SIGNIFICANCE, "queries": len(ids)}


def compare(
    queries: list[dict[str, Any]], qrels: dict[str, dict[str, int]], baseline: Run, run: Run
) -> dict[str, Any]:
    """Tests of MRR@10 and nDCG@10 and the mean RBO, each with the number of its queries.

    Raises ValueError for a query type that score.py does not count yet and for a run that
    holds no query of the version.
    """
    uncounted = {query["type"] for query in queries} - set(KNOWN_ITEM_TYPES) - set(TOPIC_TYPES)
    if uncounted:
        raise ValueError(f"score.py does not count the query types {sorted(uncounted)} yet")
    ids = {query["id"] for query in queries}
    for name, ranked in (("baseline", baseline), ("run", run)):
        if not ids & ranked.keys():
            raise ValueError(f"the {name} holds no query of this version")
    known = [query["id"] for query in queries if query["type"] in KNOWN_ITEM_TYPES]
    topics = judged_topics(queries, qrels)
    first = per_query(queries, qrels, baseline)
    second = per_query(queries, qrels, run)
    overlaps = [
        value
        for query in queries
        if (value := rbo(baseline.get(query["id"], []), run.get(query["id"], []))) is not None
    ]
    return {
        "mrr@10": run_randomization_test(first, second, known, "mrr@10"),
        "ndcg@10": run_randomization_test(first, second, topics, "ndcg@10"),
        "rbo": {
            "mean": statistics.fmean(overlaps) if overlaps else None,
            "queries": len(overlaps),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("baseline", type=Path, help="TREC run of the baseline")
    parser.add_argument("run", type=Path, help="TREC run compared with the baseline")
    args = parser.parse_args()

    queries = load_queries(args.version)
    qrels = load_qrels(args.version)
    baseline = load_run(args.baseline if args.baseline.is_absolute() else REPO_ROOT / args.baseline)
    run = load_run(args.run if args.run.is_absolute() else REPO_ROOT / args.run)
    try:
        result = compare(queries, qrels, baseline, run)
    except ValueError as err:
        raise SystemExit(f"compare_runs.py: {err}") from err
    header = {
        "version": args.version,
        "baseline": args.baseline.as_posix(),
        "run": args.run.as_posix(),
    }
    print(json.dumps({**header, **result}, indent=2))


if __name__ == "__main__":
    main()
