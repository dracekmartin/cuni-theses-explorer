"""Write a run that another experiment made over the index of the whole university again,
with each member of a group of v3 as the record that stands for it, and its results file.

The corpus of v3 holds one record per group of records of one thesis, and a known-item
query has that record as its target (eval/README.md). The index of the whole university
holds every record with a text, so a run over it can rank a member of a group, the same
thesis under another handle, where eval/score.py expects the representative. A run over
a larger index writes a member as its representative and leaves out a repeated one. The
search of DSpace does that as it writes its run (experiment 05), this script does it for
a run written without the groups, such as the exact search of experiment 08. Like the
search of DSpace it also leaves out a thesis outside corpus.txt, such as a group whose
representative has no stored text.

Usage, from the root of the repository:
    uv run python experiments/02-eval-set/represent_groups.py --version v3/dev \\
        --source <results file of the run> --experiment 05-search-v1 --setup bge-m3-semantic
    uv run python eval/score.py --version v3/dev \\
        --results experiments/05-search-v1/results/v3/dev/bge-m3-semantic.json

Outputs: the run data/runs/<experiment>/<version>/<setup>.run in the copy of the repository
that runs the script, where eval/score.py looks for it, and the results file
experiments/<experiment>/results/<version>/<setup>.json with the pipeline and the cost of
the source.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from common import REPO_ROOT, shown, utf8_stdout

# Handles with the score column of the run, best first.
Ranking = list[tuple[str, str]]


def read_groups(version: str) -> dict[str, str]:
    """The representative of every record of a group, from groups.txt of the version."""
    path = REPO_ROOT / "eval" / version.split("/")[0] / "groups.txt"
    pairs = (line.split() for line in path.read_text(encoding="utf-8").splitlines() if line)
    return {member: best for member, best in pairs}


def read_corpus(version: str) -> set[str]:
    return set((REPO_ROOT / "eval" / version / "corpus.txt").read_text(encoding="utf-8").split())


def read_run(path: Path) -> dict[str, Ranking]:
    """The ranking of each query of a TREC run, ordered by the rank column."""
    rows: dict[str, list[tuple[int, str, str]]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            query_id, _, handle, rank, score, *_ = line.split()
            rows.setdefault(query_id, []).append((int(rank), handle, score))
    return {
        query_id: [(handle, score) for _, handle, score in sorted(found)]
        for query_id, found in rows.items()
    }


def represent(ranking: Ranking, stands_for: dict[str, str], corpus: set[str]) -> Ranking:
    """The theses of the corpus in the ranking, each member as its representative at the place
    where the group first appears, and with the score of that record."""
    seen: set[str] = set()
    kept: Ranking = []
    for handle, score in ranking:
        thesis = stands_for.get(handle, handle)
        if thesis in corpus and thesis not in seen:
            seen.add(thesis)
            kept.append((thesis, score))
    return kept


def write_run(path: Path, rankings: dict[str, Ranking], setup: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for query_id, ranking in rankings.items():
            for rank, (handle, score) in enumerate(ranking, start=1):
                file.write(f"{query_id} Q0 {handle} {rank} {score} {setup}\n")


def write_results(
    path: Path, source: dict[str, Any], experiment: str, setup: str, run_name: str
) -> None:
    results = {
        "experiment": experiment,
        "setup": setup,
        "description": (
            f"The run of the setup {source['setup']} of experiment {source['experiment']},"
            " a member of a group counted as the record that stands for it, once."
        ),
        "run": run_name,
        "pipeline": source["pipeline"],
        "cost": source["cost"],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="a part of v3, such as v3/dev")
    parser.add_argument("--source", required=True, type=Path, help="results file of the run")
    parser.add_argument("--experiment", required=True, help="experiment that reports the run")
    parser.add_argument("--setup", required=True, help="name of the setup in that experiment")
    args = parser.parse_args()
    utf8_stdout()

    source = json.loads(args.source.read_text(encoding="utf-8"))
    rankings = read_run(REPO_ROOT / source["run"])
    stands_for = read_groups(args.version)
    corpus = read_corpus(args.version)
    represented = {
        query_id: represent(ranking, stands_for, corpus) for query_id, ranking in rankings.items()
    }

    run_name = f"data/runs/{args.experiment}/{args.version}/{args.setup}.run"
    write_run(REPO_ROOT / run_name, represented, args.setup)
    results_path = REPO_ROOT / "experiments" / args.experiment / "results" / args.version
    write_results(
        results_path / f"{args.setup}.json", source, args.experiment, args.setup, run_name
    )

    lines = [handle for ranking in rankings.values() for handle, _ in ranking]
    members = sum(stands_for.get(handle, handle) != handle for handle in lines)
    outside = sum(stands_for.get(handle, handle) not in corpus for handle in lines)
    left_out = len(lines) - sum(len(ranking) for ranking in represented.values())
    print(
        f"{len(rankings)} queries, {members} lines with a member, {outside} outside the corpus,"
        f" {left_out} lines left out"
    )
    print(f"run {run_name}, results {shown(results_path / f'{args.setup}.json')}")


if __name__ == "__main__":
    main()
