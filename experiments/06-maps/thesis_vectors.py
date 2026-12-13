"""Build two thesis vectors for the map: the mean of the chunks, and the title with the abstract.

The design of the map leaves open whether a thesis is the mean of its chunks or its
title with the abstract. The chunk mean costs nothing, because index build 1 holds the
chunk vectors, and PostgreSQL averages them. The title with the abstract is embedded
with BGE-M3 on the CPU of the desktop, so the script records the speed, which tells how
long the whole university would take.

The rest of the map reads only the neighbor graph of a representation, so the script
also stores the nearest theses by each vector. A representation that has no single
vector per thesis, such as chunk_pairs.py, stores a graph of the same form and can take
the place of either one without a change elsewhere. compare_neighbors.py compares the
graphs.

A file that exists is not built again, unless `--force` names its representation. The
graphs of chunk_pairs.py take their candidates from the chunk mean, so after
`--force chunk-mean` that script has to run again.

Run from the repository root, with the password of the dev database in
EXPLORER_DATABASE_PASSWORD:

    uv run python experiments/06-maps/thesis_vectors.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

import numpy as np
from common import (
    MAP_ENTRIES_SQL,
    WORK_DIR,
    Matrix,
    Thesis,
    connect_dev,
    find_map_theses,
    find_nearest,
    graph_file,
    load_vectors,
    normalize_rows,
    save_graph,
    save_vectors,
    vectors_file,
    write_theses,
)

REPRESENTATIONS = ("chunk-mean", "title-abstract")
BATCH = 64

_CHUNK_MEAN_SQL = f"SELECT e.thesis_id, avg(e.vector::vector)::text {MAP_ENTRIES_SQL} GROUP BY 1"


def build_chunk_mean_vectors(connection: Any, theses: list[Thesis]) -> Matrix:
    """Return the normalized mean of the chunk vectors of each thesis, in the order of `theses`."""
    rows = connection.execute(_CHUNK_MEAN_SQL).fetchall()
    # pgvector sends a vector as text in brackets, which is a JSON list.
    means = {thesis_id: json.loads(text) for thesis_id, text in rows}
    vectors = np.array([means[thesis.thesis_id] for thesis in theses], dtype=np.float32)
    return normalize_rows(vectors)


def text_of(thesis: Thesis) -> str:
    """Return the title and, if the thesis has one, the abstract, as BGE-M3 reads them."""
    if thesis.abstract:
        return f"{thesis.title}\n\n{thesis.abstract}"
    return thesis.title


def build_title_abstract_vectors(theses: list[Thesis]) -> tuple[Matrix, dict[str, Any]]:
    """Return the BGE-M3 vector of the title with the abstract of each thesis, and the timing.

    The texts go to the model sorted by length, so that a batch pads little.
    """
    import torch

    from explorer_models_local.bge_m3 import BgeM3Params, build

    started = time.perf_counter()
    encoder = build(BgeM3Params(device="cpu"))
    loaded = time.perf_counter()
    texts = [text_of(thesis) for thesis in theses]
    order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
    vectors = np.zeros((len(texts), encoder.dimension), dtype=np.float32)
    for start in range(0, len(order), BATCH):
        batch = order[start : start + BATCH]
        vectors[batch] = encoder.embed_chunks([texts[index] for index in batch])
        done = start + len(batch)
        rate = done / (time.perf_counter() - loaded)
        print(f"  {done}/{len(texts)} texts, {rate:.1f} per second", file=sys.stderr)
    seconds = time.perf_counter() - loaded
    timing = {
        "texts": len(texts),
        "with_abstract": sum(1 for thesis in theses if thesis.abstract),
        "mean_characters": round(sum(len(text) for text in texts) / len(texts)),
        "model_load_seconds": round(loaded - started, 1),
        "encode_seconds": round(seconds, 1),
        "texts_per_second": round(len(texts) / seconds, 2),
        "torch_threads": torch.get_num_threads(),
    }
    return vectors, timing


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the thesis vectors and their graphs.")
    parser.add_argument("--force", nargs="*", choices=REPRESENTATIONS, default=[])
    args = parser.parse_args()

    connection = connect_dev()
    theses = find_map_theses(connection)
    write_theses(theses)
    ids = [thesis.thesis_id for thesis in theses]
    print(f"{len(theses)} public theses with chunks", file=sys.stderr)

    if "chunk-mean" in args.force or not vectors_file("chunk-mean").exists():
        path = save_vectors("chunk-mean", ids, build_chunk_mean_vectors(connection, theses))
        print(f"wrote {path}", file=sys.stderr)
    if "title-abstract" in args.force or not vectors_file("title-abstract").exists():
        vectors, timing = build_title_abstract_vectors(theses)
        path = save_vectors("title-abstract", ids, vectors)
        (WORK_DIR / "title-abstract-timing.json").write_text(
            json.dumps(timing, indent=2), encoding="utf-8"
        )
        print(f"wrote {path}: {json.dumps(timing)}", file=sys.stderr)
    for representation in REPRESENTATIONS:
        if representation in args.force or not graph_file(representation).exists():
            neighbors, similarities = find_nearest(load_vectors(representation, ids))
            path = save_graph(representation, ids, neighbors, similarities)
            print(f"wrote {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
