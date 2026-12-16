"""Find the 200 nearest chunks of the whole university for each query, then rerank the 50 best.

It runs on a GPU node of the MFF cluster, in the environment of the job scripts of
apps/explorer-batch/slurm/, over the run folder of chunks-1000.bge-m3: the export in `in/`
and its vectors in `out/`. The first stage repeats the setup `exact` of experiment 08: each
query against every vector, the 200 chunks with the highest cosine. The vectors go through
the same roundings as there, where they passed through halfvec in bench-db, so both find
the same chunks. The second stage scores the 50 best chunks of each query with
bge-reranker-v2-m3, as the setup bge-m3-rerank of experiment 05 does. Thesis ids stay off
the cluster, so the script writes chunk ids and scores, and write_runs.py on the desktop
turns them into runs of theses.

The work folder holds the queries: `queries.json` and `queries.npy` from encode_queries.py
of experiment 08, `queries.jsonl` with the id and the text of each query of eval/v3/dev,
and optionally `exact-08.npz`, the result of exact_search.py of experiment 08, for
a comparison of the first stage. The script writes `candidates.npz` and `summary.json`
there.

Usage, on the cluster from the root of the copy of the repository:
    sbatch -A ksiprj experiments/09-university-rerank/rerank.sbatch <run folder> <work folder>
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import time
from collections import defaultdict, deque
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from importlib.metadata import version
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from explorer.cluster_jobs.shards import (
    INPUT,
    OUTPUT,
    ExportManifest,
    read_export_manifest,
    read_shard_vectors,
)

# The chunks per query of the first stage, `chunk_pool` of bge-m3-rerank and DEPTH of
# experiment 08.
DEPTH = 200
# The chunks per query that the cross-encoder scores, as in bge-m3-rerank.
CANDIDATES = 50
RERANKER = "BAAI/bge-reranker-v2-m3"
MAX_LENGTH = 512
# Threads that read and check shards while the GPU searches, as many as the job has CPUs.
THREADS = 8
# Shards that the threads read ahead, about 30 MB each in memory.
READ_AHEAD = 32
# A place packs the shard and the line of a chunk into one number: shard << 32 | line.
LINE_BITS = 32


@dataclass(frozen=True, slots=True)
class ShardChunks:
    """The chunks of one shard: their ids, their lines in the shard and their vectors."""

    number: int
    chunk_ids: NDArray[np.int64]
    lines: NDArray[np.int64]
    vectors: NDArray[np.float16]


@dataclass(frozen=True, slots=True)
class Found:
    """The `DEPTH` chunks nearest to each query, best first, of equal cosines the lower id."""

    chunk_ids: NDArray[np.int64]
    cosines: NDArray[np.float32]
    places: NDArray[np.int64]
    searched: int


def read_queries(work: Path) -> tuple[list[str], NDArray[np.float32], list[str]]:
    """Return the id, the vector and the text of each query, in the order of `queries.json`.

    The vectors are rounded to float16, as load_query_vectors of experiment 08 rounds them.
    """
    query_ids: list[str] = json.loads((work / "queries.json").read_text(encoding="utf-8"))
    vectors = np.load(work / "queries.npy").astype(np.float16).astype(np.float32)
    with (work / "queries.jsonl").open(encoding="utf-8") as file:
        texts = {query["id"]: query["text"] for query in map(json.loads, file)}
    if len(vectors) != len(query_ids) or set(texts) != set(query_ids):
        raise ValueError("queries.json, queries.npy and queries.jsonl hold different queries")
    return query_ids, vectors, [texts[query_id] for query_id in query_ids]


def read_shard_chunks(run: Path, manifest: ExportManifest, number: int) -> ShardChunks:
    """Return the chunks of shard `number` with vectors as bench-db of experiment 08 holds them.

    copy_university.py of experiment 08 takes the vectors from read_shard_vectors and stores
    them as halfvec, so they are rounded to float16 here too. The rows without a chunk id
    hold the reference texts of the model and stay out.
    """
    description, vectors = read_shard_vectors(run / OUTPUT, number)
    shard = manifest.shards[number]
    if (description.shard_sha256, description.encoder) != (shard.sha256, manifest.encoder):
        raise ValueError(f"the vectors of shard {number} are of another export or encoder")
    lines = [line for line, key in enumerate(description.keys) if key[0] is not None]
    if any(description.keys[line][1] != "chunk" for line in lines):
        raise ValueError(f"shard {number} holds an id of something other than a chunk")
    return ShardChunks(
        number,
        np.array([description.keys[line][0] for line in lines], dtype=np.int64),
        np.array(lines, dtype=np.int64),
        vectors[lines].astype(np.float16),
    )


def read_all_shards(run: Path, manifest: ExportManifest) -> Iterator[ShardChunks]:
    """Yield the chunks of every shard in the order of the export, read ahead by threads."""
    numbers = iter(range(len(manifest.shards)))
    with ThreadPoolExecutor(THREADS) as pool:
        pending: deque[Future[ShardChunks]] = deque(
            pool.submit(read_shard_chunks, run, manifest, number)
            for number in islice(numbers, READ_AHEAD)
        )
        while pending:
            shard = pending.popleft().result()
            following = next(numbers, None)
            if following is not None:
                pending.append(pool.submit(read_shard_chunks, run, manifest, following))
            yield shard


def search(run: Path, manifest: ExportManifest, queries: NDArray[np.float32]) -> Found:
    """Return the `DEPTH` chunks with the highest cosine to each query among all chunks of `run`.

    The cosine is computed in float32 as exact_search.py of experiment 08 does, so a score
    can differ from that one in its last digits, because the GPU sums in another order.
    """
    device = torch.device("cuda")
    query_block = torch.from_numpy(queries).to(device)
    query_block /= torch.linalg.vector_norm(query_block, dim=1, keepdim=True)
    best_scores = torch.empty((len(queries), 0), dtype=torch.float32, device=device)
    best_ids = torch.empty((len(queries), 0), dtype=torch.int64, device=device)
    best_places = torch.empty((len(queries), 0), dtype=torch.int64, device=device)
    searched = 0
    started = time.monotonic()
    for shard in read_all_shards(run, manifest):
        block = torch.from_numpy(shard.vectors).to(device).float()
        block /= torch.linalg.vector_norm(block, dim=1, keepdim=True)
        scores, columns = torch.topk(query_block @ block.T, min(DEPTH, len(block)), dim=1)
        ids = torch.from_numpy(shard.chunk_ids).to(device)[columns]
        places = torch.from_numpy((shard.number << LINE_BITS) | shard.lines).to(device)[columns]
        merged = torch.cat([best_scores, scores], dim=1)
        best_scores, keep = torch.topk(merged, min(DEPTH, merged.shape[1]), dim=1)
        best_ids = torch.gather(torch.cat([best_ids, ids], dim=1), 1, keep)
        best_places = torch.gather(torch.cat([best_places, places], dim=1), 1, keep)
        searched += len(block)
        if (shard.number + 1) % 500 == 0:
            print(
                f"searched {shard.number + 1} of {len(manifest.shards)} shards, "
                f"{time.monotonic() - started:.0f} s",
                flush=True,
            )
    if searched != manifest.chunks:
        raise ValueError(f"searched {searched} chunks, the export holds {manifest.chunks}")
    chunk_ids, cosines, places = (
        tensor.cpu().numpy() for tensor in (best_ids, best_scores, best_places)
    )
    order = np.lexsort((chunk_ids, -cosines), axis=1)
    return Found(
        np.take_along_axis(chunk_ids, order, axis=1),
        np.take_along_axis(cosines, order, axis=1),
        np.take_along_axis(places, order, axis=1),
        searched,
    )


def read_texts(
    run: Path, manifest: ExportManifest, places: NDArray[np.int64], chunk_ids: NDArray[np.int64]
) -> dict[int, str]:
    """Return the text of the chunk at each of `places`, by chunk id, from the input shards.

    read_shard of explorer.cluster_jobs validates every line of a shard, and the
    cross-encoder needs only a few lines of each, so this reads them with json and checks
    the SHA-256 of each shard against the manifest as read_shard does.
    """
    wanted: defaultdict[int, dict[int, int]] = defaultdict(dict)
    for place, chunk_id in zip(places.ravel().tolist(), chunk_ids.ravel().tolist(), strict=True):
        wanted[place >> LINE_BITS][place & ((1 << LINE_BITS) - 1)] = chunk_id

    def read(number: int) -> dict[int, str]:
        shard = manifest.shards[number]
        content = (run / INPUT / shard.name).read_bytes()
        if hashlib.sha256(content).hexdigest() != shard.sha256:
            raise ValueError(f"{shard.name}: the SHA-256 differs from the manifest")
        # Only "\n" ends a line, as in read_shard.
        lines = gzip.decompress(content).decode("utf-8").split("\n")
        texts: dict[int, str] = {}
        for line, chunk_id in wanted[number].items():
            text = json.loads(lines[line])
            if (text["chunk_id"], text["kind"]) != (chunk_id, "chunk"):
                raise ValueError(f"{shard.name}: line {line} is not chunk {chunk_id}")
            texts[chunk_id] = text["text"]
        return texts

    texts: dict[int, str] = {}
    with ThreadPoolExecutor(THREADS) as pool:
        for part in pool.map(read, sorted(wanted)):
            texts.update(part)
    return texts


def rerank(
    query_texts: Sequence[str], chunk_ids: NDArray[np.int64], texts: Mapping[int, str]
) -> NDArray[np.float32]:
    """Return the score of the cross-encoder for each query and each of its chunks in `chunk_ids`.

    The model loads and scores as in run.py and ranking.rerank of experiment 05: in float16,
    one query at a time, in batches of 32 pairs.
    """
    from sentence_transformers import CrossEncoder

    reranker = CrossEncoder(
        RERANKER,
        max_length=MAX_LENGTH,
        device="cuda",
        model_kwargs={"torch_dtype": torch.float16},
    )
    scores = np.empty(chunk_ids.shape, dtype=np.float32)
    started = time.monotonic()
    for number, (query, ids) in enumerate(zip(query_texts, chunk_ids.tolist(), strict=True)):
        scores[number] = reranker.predict(
            [(query, texts[chunk_id]) for chunk_id in ids], batch_size=32, show_progress_bar=False
        )
        if (number + 1) % 200 == 0:
            print(
                f"reranked {number + 1} of {len(query_texts)} queries, "
                f"{time.monotonic() - started:.0f} s",
                flush=True,
            )
    return scores


def compare_with_exact(path: Path, query_ids: Sequence[str], found: Found) -> dict[str, Any]:
    """Return how far the first stage agrees with exact_search.py of experiment 08."""
    reference = np.load(path)
    if reference["query_ids"].tolist() != list(query_ids):
        raise ValueError(f"{path} holds other queries")
    same_order = [
        np.array_equal(theirs, ours)
        for theirs, ours in zip(reference["chunk_ids"], found.chunk_ids, strict=True)
    ]
    same_head = [
        np.array_equal(theirs[:CANDIDATES], ours[:CANDIDATES])
        for theirs, ours in zip(reference["chunk_ids"], found.chunk_ids, strict=True)
    ]
    same_set = [
        set(theirs.tolist()) == set(ours.tolist())
        for theirs, ours in zip(reference["chunk_ids"], found.chunk_ids, strict=True)
    ]
    return {
        "queries": len(query_ids),
        "same_200_chunks_in_order": sum(same_order),
        "same_50_best_chunks_in_order": sum(same_head),
        "same_200_chunks": sum(same_set),
        "largest_cosine_difference_at_a_rank": float(
            np.abs(reference["scores"] - found.cosines).max()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Search all chunks for each query exactly, then rerank the 50 best."
    )
    parser.add_argument("run", type=Path, help="the run folder of the export, with in/ and out/")
    parser.add_argument("work", type=Path, help="the folder of the queries and of the result")
    args = parser.parse_args()
    # Without TF32, a product of float32 keeps the precision of exact_search.py.
    torch.backends.cuda.matmul.allow_tf32 = False
    query_ids, queries, query_texts = read_queries(args.work)
    manifest = read_export_manifest(args.run / INPUT)
    started = time.monotonic()
    found = search(args.run, manifest, queries)
    search_seconds = time.monotonic() - started
    print(
        f"searched {found.searched} chunks for {len(query_ids)} queries in {search_seconds:.0f} s"
    )
    started = time.monotonic()
    texts = read_texts(
        args.run, manifest, found.places[:, :CANDIDATES], found.chunk_ids[:, :CANDIDATES]
    )
    read_seconds = time.monotonic() - started
    print(f"read {len(texts)} texts in {read_seconds:.0f} s", flush=True)
    started = time.monotonic()
    scores = rerank(query_texts, found.chunk_ids[:, :CANDIDATES], texts)
    rerank_seconds = time.monotonic() - started
    np.savez(
        args.work / "candidates.npz",
        query_ids=np.array(query_ids),
        chunk_ids=found.chunk_ids,
        cosines=found.cosines,
        rerank_scores=scores,
    )
    exact = args.work / "exact-08.npz"
    summary = {
        "chunks": found.searched,
        "queries": len(query_ids),
        "depth": DEPTH,
        "candidates": CANDIDATES,
        "reranker": RERANKER,
        "max_length": MAX_LENGTH,
        "search_seconds": round(search_seconds, 1),
        "read_texts_seconds": round(read_seconds, 1),
        "rerank_seconds": round(rerank_seconds, 1),
        "node": os.environ.get("SLURMD_NODENAME"),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "sentence_transformers": version("sentence-transformers"),
        "transformers": version("transformers"),
        "compared_with_exact_of_08": (
            compare_with_exact(exact, query_ids, found) if exact.exists() else None
        ),
    }
    (args.work / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
