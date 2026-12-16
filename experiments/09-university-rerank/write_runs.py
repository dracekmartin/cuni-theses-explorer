"""Turn the chunks that search_rerank.py found on the cluster into two runs of theses.

The run `exact` ranks each thesis by its best chunk among the 200 nearest to the query, as
the setup `exact` of experiment 08 does. The run `bge-m3-rerank` puts the 50 best chunks in
the order of the scores of the cross-encoder, keeps the other 150 behind them in the order
of the cosine, and then ranks each thesis by its first chunk, as the setup bge-m3-rerank of
experiment 05 does. Both runs come from the same chunks. The database of
config/deployment/full.toml tells the thesis of each chunk, because the cluster holds no
thesis ids. The script writes the runs and their results files into
data/09-university-rerank/ of the main checkout, next to `candidates.npz` from the
cluster, and compares the run `exact` with that of experiment 08 when it finds it. As
there, both runs rank every thesis that has a chunk, also twin records of one thesis,
so represent_groups.py of experiment 02 writes them again with the groups of v3.

Usage, from the root of the repository, with the password of the database of full.toml:
    EXPLORER_DATABASE_PASSWORD=... uv run python experiments/09-university-rerank/write_runs.py
    uv run python experiments/02-eval-set/represent_groups.py --version v3/dev \\
        --source <data>/results/exact.json --experiment 09-university-rerank --setup exact
    python eval/score.py --version v3/dev \\
        --results experiments/09-university-rerank/results/v3/dev/exact.json
then the last two again for bge-m3-rerank.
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
from psycopg import sql

from explorer.db.connection import connect
from explorer.deployment import load_deployment
from explorer.texts.chunker import schema_of_chunking

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = "09-university-rerank"
UNIVERSITY_DEPLOYMENT = REPO_ROOT / "config" / "deployment" / "full.toml"
# The chunks per query that the cross-encoder scored, CANDIDATES of search_rerank.py.
CANDIDATES = 50
# The theses per query in a run, the limit of eval/README.md.
RUN_THESES = 100

Ranking = list[tuple[str, float]]


def find_data_folder(experiment: str) -> Path:
    """Return the folder of `experiment` in data/ of the main checkout.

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
    return Path(common).parent / "data" / experiment


def find_theses(chunk_ids: NDArray[np.int64]) -> dict[int, str]:
    """Return the thesis of each chunk of sentences_1000 in `chunk_ids`, from the database.

    The query reads the chunks through their primary key. A plan that reads all 31 million
    chunks instead would load the database for minutes while other measurements run on the
    same computer, so the script prints the plan first and stops on such a plan.
    """
    deployment = load_deployment(UNIVERSITY_DEPLOYMENT, os.environ)
    statement = sql.SQL("SELECT id, thesis_id FROM {}.chunks WHERE id = ANY(%s)").format(
        sql.Identifier(schema_of_chunking("sentences_1000"))
    )
    wanted = np.unique(chunk_ids).tolist()
    with connect(deployment.config.database, deployment.secrets.database_password) as university:
        explain = sql.SQL("EXPLAIN ") + statement
        plan = [str(row[0]) for row in university.execute(explain, (wanted,))]
        # The condition of the plan lists every chunk id.
        print("\n".join(line[:120] for line in plan))
        if any("Seq Scan" in line for line in plan):
            raise SystemExit("the plan reads every chunk, run the script when the computer is idle")
        with university.transaction():
            # The deployment allows a statement 30 s. On 2026-12-15 the 201,570 chunks of the
            # runs took longer, because their rows lie all over the table with the texts.
            university.execute("SET LOCAL statement_timeout = 0")
            theses = {
                int(chunk_id): str(thesis)
                for chunk_id, thesis in university.execute(statement, (wanted,))
            }
    if len(theses) != len(wanted):
        raise ValueError(f"the database knows {len(theses)} of {len(wanted)} chunks")
    return theses


def rank_by_cosine(chunks: Sequence[tuple[str, float]]) -> Ranking:
    """Return the `RUN_THESES` best theses, each with the cosine of its best chunk.

    `chunks` holds the thesis and the cosine of each chunk, best first. Of equal cosines the
    lower thesis id comes first, as rank_theses of experiment 08 orders them.
    """
    theses: dict[str, float] = {}
    for thesis_id, score in chunks:
        theses.setdefault(thesis_id, score)
    return sorted(theses.items(), key=lambda thesis: (-thesis[1], thesis[0]))[:RUN_THESES]


def rank_after_reranking(
    theses: Sequence[str], cosines: Sequence[float], rerank_scores: Sequence[float]
) -> Ranking:
    """Return the `RUN_THESES` first theses of the chunks in the order of the reranking.

    The `CANDIDATES` best chunks go first, ordered by the score of the cross-encoder, of
    equal scores in the order of the cosine. The rest follow in the order of the cosine, as
    in ranking.rerank of experiment 05. A thesis takes the place and the score of its first
    chunk, as to_theses of experiment 05 does, so the score of a thesis from the head is that
    of the cross-encoder and the score of one from the rest is a cosine.
    """
    head = sorted(zip(theses[:CANDIDATES], rerank_scores, strict=True), key=lambda chunk: -chunk[1])
    ranking: dict[str, float] = {}
    for thesis_id, score in [*head, *zip(theses[CANDIDATES:], cosines[CANDIDATES:], strict=True)]:
        ranking.setdefault(thesis_id, float(score))
    return list(ranking.items())[:RUN_THESES]


def write_run(folder: Path, setup: str, rankings: Mapping[str, Ranking]) -> Path:
    """Write the theses of each query as a TREC run and return its path."""
    path = folder / "runs" / f"{setup}.run"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{query_id} Q0 {thesis_id} {rank} {score:.6f} {setup}"
        for query_id, theses in rankings.items()
        for rank, (thesis_id, score) in enumerate(theses, start=1)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def write_results(
    folder: Path, setup: str, description: str, run: Path, reranking: Mapping[str, Any] | None
) -> Path:
    """Write the results file of a run for eval/score.py and return its path."""
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    results = {
        "experiment": EXPERIMENT,
        "setup": setup,
        "description": description,
        "run": str(run),
        "pipeline": {
            "harvest": {
                "source": "catalog of the whole university, config/deployment/full.toml",
                "corpus": "every thesis with a text",
            },
            "text_extraction": {"method": "explorer-batch over full.toml"},
            "chunking": {"chunking": "sentences_1000"},
            "embedding": {"model": "BAAI/bge-m3", "index_spec": "chunks-1000.bge-m3"},
            "lexical": None,
            "strategy": {"search": "exact, torch on one GPU", "chunk_pool": summary["depth"]},
            "reranking": reranking,
            "aggregation": {"method": "best chunk"},
        },
        "cost": {
            "hardware": f"MFF cluster, {summary['node']}, one {summary['gpu']}",
            "chunks": summary["chunks"],
            "search_seconds": summary["search_seconds"],
            "rerank_seconds": summary["rerank_seconds"] if reranking else None,
        },
    }
    path = folder / "results" / f"{setup}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def compare_with_exact_of_08(run: Mapping[str, Ranking]) -> str:
    """Return how many queries rank the same theses as the run `exact` of experiment 08."""
    path = find_data_folder("08-index-scale") / "university" / "runs" / "exact.run"
    if not path.exists():
        return f"{path} is missing, no comparison"
    theirs: dict[str, list[str]] = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            query_id, _, thesis_id, *_ = line.split()
            theirs.setdefault(query_id, []).append(thesis_id)
    same = sum(
        theirs.get(query_id, []) == [thesis_id for thesis_id, _ in theses]
        for query_id, theses in run.items()
    )
    return f"{same} of {len(run)} queries rank the same theses as exact of experiment 08"


def main() -> None:
    folder = find_data_folder(EXPERIMENT)
    found = np.load(folder / "candidates.npz")
    query_ids: list[str] = found["query_ids"].tolist()
    chunk_ids: NDArray[np.int64] = found["chunk_ids"]
    cosines: NDArray[np.float32] = found["cosines"]
    rerank_scores: NDArray[np.float32] = found["rerank_scores"]
    theses = find_theses(chunk_ids)
    exact: dict[str, Ranking] = {}
    reranked: dict[str, Ranking] = {}
    for number, query_id in enumerate(query_ids):
        chunk_theses = [theses[chunk_id] for chunk_id in chunk_ids[number].tolist()]
        exact[query_id] = rank_by_cosine(
            list(zip(chunk_theses, cosines[number].tolist(), strict=True))
        )
        reranked[query_id] = rank_after_reranking(
            chunk_theses, cosines[number].tolist(), rerank_scores[number].tolist()
        )
    print(compare_with_exact_of_08(exact))
    for setup, rankings, description, reranking in (
        (
            "exact",
            exact,
            "BGE-M3 alone: each query compared with every chunk on the cluster, as exact of 08.",
            None,
        ),
        (
            "bge-m3-rerank",
            reranked,
            "The same 200 chunks, the best 50 rescored by a cross-encoder, as bge-m3-rerank of 05.",
            {"model": "BAAI/bge-reranker-v2-m3", "candidates": CANDIDATES, "max_length": 512},
        ),
    ):
        run = write_run(folder, setup, rankings)
        print(f"wrote {write_results(folder, setup, description, run, reranking)}")


if __name__ == "__main__":
    main()
