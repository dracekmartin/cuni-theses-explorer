# Experiment 06: maps of the corpus

How can the theses be shown as an interactive map and a graph of topic similarity, with
filters and a generated explanation of why two theses are similar, and what should decide
which theses are neighbors?

In progress, 2026-12-13. Corpus: the 5,010 public theses of eval/v1 that have chunks in
index build 1 of the dev database (BGE-M3, chunks of 1,000 characters). Topics: eval/v1.
Builds on: experiment 05. Hardware: desktop, Ryzen 5 7600X (6 cores), no CUDA.

## Who is a neighbor

| Representation | Neighbors by | Shared with `chunk-mean` | Relevant | Not relevant | Unjudged | Same faculty | Time on the desktop |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `chunk-mean` | the mean of the chunk vectors of a thesis | 1.00 | 0.50 | 0.09 | 0.41 | 0.58 | one query in the database |
| `title-abstract` | BGE-M3 over the title and the abstract | 0.29 | 0.45 | 0.07 | 0.49 | 0.54 | 60 min, 1.4 texts per second |
| `chunk-pairs-raw` | the 3 best matches of the chunks of a thesis among the chunks of each candidate | 0.43 | 0.53 | 0.10 | 0.36 | 0.60 | 10 min for both variants |
| `chunk-pairs` | the same, each match minus its mean over the 100 candidates | 0.43 | 0.49 | 0.11 | 0.40 | 0.56 | |

Every representation writes the same file: the 30 nearest theses of each thesis with their
similarity. The map, the neighborhood of a thesis and the bridges between faculties read
only that file, so a representation without one vector per thesis, such as the chunk
pairs, replaces another without a change elsewhere. The chunk pairs only rank the 100
nearest theses by `chunk-mean` again, because all chunks against all chunks take about
10^15 multiplications.

The columns count the 10 nearest theses. Shared is the share that `chunk-mean` gives too.
Relevant, not relevant and unjudged are shares of the neighbors of the 154 theses judged
relevant to a topic of eval/v1: neighbors judged relevant or partly relevant to the same
topic, judged not relevant, or not judged. Same faculty is the share of neighbors from the
faculty of the thesis, over all 5,010 theses.

The representations disagree a lot. The title with the abstract shares 29% of the 10
neighbors with the chunk mean, and only 22% for the 864 theses without an abstract, which
are left with their title. The chunk pairs share 43% with the chunk mean, though they can
only reorder its 100 nearest, and the two chunk pair variants share 68%. In all four,
54–60% of the neighbors come from the same faculty, against 8% for random neighbors, and
85–87% are in the same language, against 76%.

On the topics, the title with the abstract finds 5.8 points fewer relevant neighbors than
the chunk mean. The 95% interval runs from 1.0 to 12.3 points when the bootstrap draws
whole topics (154 relevant theses in 22 topics). The title with the abstract also has the
most unjudged neighbors, 49%. The judged theses came from the top 10 of 16 search runs,
14 of them over chunks, so part of the gap may be relevant neighbors that nobody judged. Among its judged
neighbors, the title with the abstract has the highest share of relevant ones, 0.87
against 0.86 for the chunk mean.

`chunk-pairs-raw` finds 3.1 points more relevant neighbors than the chunk mean, with an
interval from −1.2 to 6.9, which is no clear gain. In 4.3% of its edges a declaration of
authorship or an acknowledgement makes the best pair. Subtracting the mean halves that to
2.3%, but costs 4.0 points of relevant neighbors (interval 0.8 to 7.1).

For the prototypes the map takes `chunk-mean`. No other representation does clearly
better on the topics, it covers the theses without an abstract, and it needs no model. At
1.4 texts per second, the titles and abstracts of the whole university (about 165,000
theses) would take about 33 hours on this CPU. The chunk pairs stay for the explanations
of edges, because they store the three best chunk pairs of each edge.

Reproduce from the repository root, with the dev database running and its password in
`EXPLORER_DATABASE_PASSWORD`:

```sh
uv run python experiments/06-maps/thesis_vectors.py
uv run python experiments/06-maps/chunk_pairs.py
uv run python experiments/06-maps/compare_neighbors.py
```

The outputs, three examples with the titles of the neighbors included, are in
`data/06-maps/`.
