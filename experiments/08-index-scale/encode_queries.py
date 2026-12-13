"""Embed the queries of eval/v1 with BGE-M3 on the CPU once, for every variant to reuse.

The API embeds each query alone (explorer.search.analysis). This script does the same, so
its vectors match those of a search through the API. The encoder checks its reference outputs
before the first query, as every program that uses it does.

Usage, from the root of the repository:
    uv run python experiments/08-index-scale/encode_queries.py
"""

from __future__ import annotations

import time

import numpy as np
from common import DIMENSION, read_queries, save_query_vectors

from explorer_models_local.bge_m3 import BgeM3Params, build


def main() -> None:
    queries = read_queries()
    encoder = build(BgeM3Params(device="cpu"))
    vectors = np.empty((len(queries), DIMENSION), dtype=np.float32)
    started = time.monotonic()
    for number, (_, text) in enumerate(queries):
        vectors[number] = encoder.embed_queries([text])[0]
        if (number + 1) % 100 == 0:
            print(f"{number + 1} of {len(queries)} queries, {time.monotonic() - started:.0f} s")
    save_query_vectors([query_id for query_id, _ in queries], vectors)
    print(f"{len(queries)} queries in {time.monotonic() - started:.0f} s")


if __name__ == "__main__":
    main()
