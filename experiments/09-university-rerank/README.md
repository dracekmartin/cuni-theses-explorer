# Experiment 09: the cross-encoder on the whole university

Does the cross-encoder of `bge-m3-rerank` lift BGE-M3 on all theses of the university as
much as on v1, where it raised MRR@10 from 0.894 to 0.933?

Done, 2026-12-16. Corpus: the whole university, 30,856,313 chunks of 159,535 theses, the
export of [docs/cluster.md](../../docs/cluster.md). Queries: eval/v3/dev (1,540 known-item
queries, no topics yet). Builds on: experiments 05 and 08. Hardware: MFF cluster, one
NVIDIA L40S.

| Setup | Pipeline | MRR@10 | S@1 | S@10 | S@10 cross-lingual | S@100 |
| --- | --- | --- | --- | --- | --- | --- |
| `exact` | BGE-M3 alone: each query against every chunk, a thesis by its best chunk among the 200 nearest | 0.657 | 0.566 | 0.836 | 0.808 | 0.940 |
| `bge-m3-rerank` | the same 200 chunks, the 50 best reordered by bge-reranker-v2-m3 | 0.725* | 0.642 | 0.868* | 0.841* | 0.940 |

\* differs from `exact` with p < 0.05 (paired randomization test over queries).

The texts and vectors of all chunks lie on the cluster, so one job on one GPU did all of
the computation (`search_rerank.py`). It compared the 1,540 queries with every vector in
309 s, read the texts of the 51,372 chunks the cross-encoder needed in 92 s and ran the
cross-encoder in 205 s, 0.13 s per query. Thesis ids stay off the cluster: the job writes
chunk ids and scores, and `write_runs.py` on the desktop finds the thesis of each chunk in
the database of `config/deployment/full.toml` and writes both runs from the same chunks.

The first stage repeats the setup `exact` of experiment 08, which searched the same
vectors on the desktop. For 1,528 of the 1,540 queries the 50 best chunks are the same and
in the same order, for 1,508 the 200 best are the same, and the cosines differ by at most
1.5e-6. The run `exact` ranks the same 10 best theses as experiment 08 for every query, so
its MRR@10, Success@1 and Success@10 are those of experiment 08. Its 100 theses are the
same for 1,479 queries, and the others first differ at the 18th place or later.

BGE-M3 alone is not the ceiling on the whole university. The cross-encoder raises MRR@10
from 0.657 to 0.725 and Success@1 from 0.566 to 0.642, a larger step than on v1, which has
5,029 theses (0.894 to 0.933). BGE-M3 alone brings the target into the 10 best theses for
84 % of the queries, but puts it first for only 57 % (84 % on v1). The cross-encoder reads
the query and the chunk together and puts the target first for 64 %. Success@100 stays at
0.940, because both runs take their theses from the same 200 chunks. The cross-encoder
never sees a target that BGE-M3 leaves out of the 50 best chunks. The whole university is
still much harder than v1 (0.725 against 0.933).

Both runs rank every thesis that has a chunk, as the run `exact` of experiment 08 does,
also theses that `corpus.txt` of v3/dev leaves out, such as twin records that do not stand
for their group. The search covers 159,535 theses, the corpus lists 158,091. Each run has
7,900 lines with such a thesis, and a twin record of the target ranked above it pushes the
target down, so the scores here are lower than those of runs limited to the corpus.
The runs will be written again once experiment 02 adjusts the members of a group.

The cross-encoder helps most with detail queries, and least with titles and sentences
about the thesis, where BGE-M3 alone already succeeds in over 92 %:

| Query type | Queries | S@10 `exact` | S@10 `bge-m3-rerank` |
| --- | --- | --- | --- |
| `title` | 394 | 0.944 | 0.959 |
| `about-short` | 288 | 0.847 | 0.868 |
| `about-sentence` | 396 | 0.924 | 0.937 |
| `detail` | 392 | 0.673 | 0.742 |
| `exact` | 70 | 0.600 | 0.657 |

Reproduce: on the cluster, from the root of the copy of the repository, with a work folder
that holds `queries.json` and `queries.npy` from `data/08-index-scale/university/`, the id
and the text of each query (`jq -c '{id, text}' eval/v3/dev/queries.jsonl`) as
`queries.jsonl`, and optionally `exact.npz` of experiment 08 as `exact-08.npz`:

```sh
sbatch -A ksiprj experiments/09-university-rerank/download.sbatch
sbatch -A ksiprj experiments/09-university-rerank/rerank.sbatch <run folder of chunks-1000.bge-m3> <work folder>
```

Then copy `candidates.npz` and `summary.json` into `data/09-university-rerank/` and run
on the desktop:

```sh
EXPLORER_DATABASE_PASSWORD=... uv run python experiments/09-university-rerank/write_runs.py
python eval/score.py --version v3/dev --results data/09-university-rerank/results/exact.json
python eval/score.py --version v3/dev --results data/09-university-rerank/results/bge-m3-rerank.json
python eval/compare.py --version v3/dev --baseline exact data/09-university-rerank/results/*.json
```
