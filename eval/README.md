# Evaluation data

Versioned data for measuring search quality: a fixed corpus, queries, and relevance
judgments, plus the scripts that score runs against them. Every experiment is scored
against the same files by the same code, so results of different experiments can be
compared. How a version was built is described in `experiments/02-eval-set/`.

The data here are handles, queries and labels only. Thesis texts and harvested metadata
stay in `data/`, which is not versioned.

## Versions

- Each version has its own directory: `v1/`, `v2/`, and so on.
- A version is frozen once a result has been reported against it. A changed corpus, new
  queries or new judgments make a new version. Runs are kept, so older search setups can
  be scored against a newer version again.
- Every result names the version it was scored against.

| Version | State | Contents |
| --- | --- | --- |
| v0 | pilot, frozen (reported 2026-09-25) | 592 theses: 25 departments of 6 faculties (drawn from the first 1,000 items of each faculty in API order), the theses of experiment 01 and one showcase thesis; 586 known-item queries (layer 1) written by gpt-oss-120b for 80 of them; 6 topics (layer 2) with 276 pooled theses graded by gpt-oss-120b, human check pending |
| v1 | frozen (reported 2026-10-13) | 5,029 theses: all of v0 and 4,437 of 120 departments drawn from all 17 faculties of the full harvest (experiment 04); 1,478 known-item queries (layer 1) for 200 targets, those of v0 included; 25 topics (layer 2) with relevance described in plain Czech, 1,172 pooled pairs of topic and thesis graded by gpt-oss-120b on 2026-10-13, human check postponed until the weaknesses listed in experiment 02 are settled |
| v2 | in preparation | 4,790 theses of v1 that have an abstract, without twin records of one thesis (see below), abstracts completed from the thesis text. Part `dev`: the 200 targets of v1 with 1,572 known-item queries, those of v1 and 94 of the new type `exact`, and the 25 topics of v1 with 1,154 pooled pairs of topic and thesis graded by gpt-oss-120b on 2026-11-16, human check postponed to v3. Part `test`: 200 new targets (100 Czech, 60 English, 40 Slovak theses) with 1,566 known-item queries, and 50 new topics, not judged yet |
| v3 | in preparation | The whole university, one record per group of `groups.py`. Part `dev`: the 200 targets of v2 dev with 1,540 known-item queries. Part `test`: the 200 targets of v2 test and 200 new targets drawn from the whole university, with 3,052 known-item queries. 18 targets of v2 are replaced by the record that stands for their group. `corpus.txt` in both parts lists the 158,091 public theses with a stored text that stand for themselves or their group, `groups.txt` lists the groups. The topics follow the index of the whole university (experiment 02, Plan of v3) |

### Parts of v2

- v2 has two parts, `eval/v2/dev/` and `eval/v2/test/`, each with the files below and
  the same `corpus.txt`. A part is scored like a version: `--version v2/dev`.
- Settings of a search setup are chosen on `dev` only. `test` measures the chosen setups.
- `dev` stays open. Before the topic score of a new setup on `dev` counts, the theses of
  its top 10 without a judgment get one from the same LLM and prompt. `compare.py` scores
  all runs against the same qrels at once, so a comparison holds.
- `test` is judged for the setups chosen on `dev` and the baselines, then frozen. A later
  setup reports judged@10 with its score.
- `groups.txt` lists records of one thesis (a rigorous thesis and the thesis it grew from,
  attempts at one defence): a member and its representative per line. The corpus holds
  only representatives. A run over a larger index writes a member as its representative
  and leaves out a repeated one.
- The texts are those of v1, so embeddings of their chunks stay valid. Units built from
  metadata need new embeddings, since `data/eval-v2/corpus.jsonl` has completed abstracts
  (the field `abstract_source` tells where each came from).
- Both parts have known-item queries of a new type `exact`: a name, code, abbreviation or
  number of a law that only the target holds in the corpus. A term alone has the language
  of its words. A name of a person or a code has none (`lang: null`, id `<group>-none`).
  `score.py` counts them as known-item queries. No result on v2 was scored before it did.
- Queries are Czech and English. A Slovak thesis keeps its Slovak title as a title query,
  and an exact term copied from its text, but v2 has no Slovak query that an LLM wrote,
  because nobody checks them.

## Files of a version

### corpus.txt

One handle per line, sorted, for example `20.500.11956/184050`. The corpus is the whole
search space: runs rank these theses and nothing else.

### queries.jsonl

One JSON object per line.

| Field | Meaning |
| --- | --- |
| `id` | unique query id, `<group>-<lang>` |
| `group` | the same query in Czech and in English; for `title` it pairs the original and the translated title |
| `lang` | language of the query: `cs` or `en` for generated queries; a `title` query carries the language of the title (`sk`, `de`, ...) |
| `type` | layer 1 (known-item): `title`, `about-short`, `about-sentence`, `detail` and `exact` (from v2), layer 2: `topic` |
| `text` | the query as a user would type it |
| `target` | layer 1: handle of the thesis the query was made from, otherwise `null` |
| `target_lang` | layer 1: language of that thesis (`cs`, `en`, `sk`, ...), otherwise `null` |
| `narrative` | layer 2: what counts as relevant, written for the judges, otherwise `null` |

Group ids are `ki-NNNN-<type>` for known-item queries (NNNN numbers the target thesis) and
`topic-NN` for topics.

### qrels.txt

TREC qrels, one judgment per line, fields separated by spaces:

```text
query_id 0 handle grade
```

| Grade | Meaning |
| --- | --- |
| 2 | relevant: the thesis is about the topic; for a known-item query, its target |
| 1 | partially relevant: the thesis touches the topic or covers a part of it |
| 0 | judged and not relevant |

A known-item query has exactly one line, its target with grade 2. A topic has one line per
judged thesis, grade 0 included, so that an unjudged result can be told apart from
a judged non-relevant one.

## Runs

A run is the output of one search setup for every query of a version, in TREC run format,
one line per returned thesis:

```text
query_id Q0 handle rank score setup_name
```

- Lines rank theses, not chunks. Aggregation to theses happens before writing.
- At most 100 theses per query, ranks start at 1. A query without results has no lines.
- The scorer orders results by `rank`. The `score` column is kept for inspection only.
- Runs live in `data/runs/<experiment>/<setup>.run`. They are not versioned, because the
  experiment can reproduce them.

## Metrics

`score.py` computes them the same way for every run.

| Layer | Metrics |
| --- | --- |
| known-item (`title`, `about-*`, `detail`, `exact`) | MRR@10, Success@1, Success@10 and Success@100, split by type and by query language against thesis language. A query without a language is neither cross-lingual nor in the same language |
| topic | nDCG@10 with grades as gains; P@10 and Recall@100 counting grade 1 and 2 as relevant; judged@10, the share of the top 10 that has a judgment |
| consistency | rank-biased overlap (p = 0.9) between the two language versions of each group, averaged per type |

Differences between two runs are tested with a paired randomization test over queries,
and results mark those with p < 0.05.

## Results files

An experiment keeps one `results/<setup>.json` per search setup. The experiment writes
the run path, the pipeline and the cost; `score.py` adds `eval_version` and `metrics`.

```json
{
  "experiment": "03-search-setups",
  "setup": "bge-m3-hybrid",
  "run": "data/runs/03-search-setups/bge-m3-hybrid.run",
  "pipeline": {
    "harvest": {"source": "DSpace REST", "corpus": "eval/v1"},
    "text_extraction": {"method": "DSpace TEXT bundle"},
    "chunking": {"max_chars": 1000, "split": "sentence", "overlap": 0},
    "embedding": {"model": "BAAI/bge-m3", "query_prompt": null, "passage_prompt": null},
    "lexical": {"method": "BM25Okapi", "lemmatizer": "simplemma cs, en"},
    "strategy": {"fusion": "rrf", "k": 60, "chunk_pool": 200},
    "reranking": null,
    "aggregation": {"method": "best chunk"}
  },
  "cost": {
    "hardware": "laptop, RTX 4050 6 GB",
    "index_seconds": 0,
    "chunks": 0,
    "index_bytes": 0,
    "query_ms_median": 0
  },
  "eval_version": "v1",
  "metrics": {}
}
```

The pipeline keys are the stages of the experiment card in `experiments/TEMPLATE.md`.
A stage the setup does not use is `null`.

The evaluation tool of the application, `explorer-eval`, writes its results files to
`results/<version>/<setup>.json` in the root of the repository, such as
`results/v2/dev/bge-m3-dense.json`, and git keeps them. Its runs lie in
`data/runs/explorer-eval/<version>/<setup>.run`, so runs over different versions do not
overwrite each other. Its pipeline holds the steps of the setup with their parameters and
the index build of each index spec. Its cost holds the median and the 95th percentile of
the query times and the median time of each stage of the search, without the cost of the
index. The results file adds the fingerprint of the setup and the queries that the query
safety check refused, which have no lines in the run.

## Usage

Planned interface of the scripts, which are in preparation:

```sh
python eval/score.py --version v1 --results experiments/05-search-v1/results/bge-m3-semantic.json
python eval/compare.py --version v1 --baseline dspace experiments/05-search-v1/results/*.json
```

`score.py` reads the run named in the results file and writes the metrics into it.
`compare.py` prints one row per results file, with significance against the baseline.
