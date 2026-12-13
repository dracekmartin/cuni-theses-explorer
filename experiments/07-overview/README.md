# Experiment 07: AI overview

Can the overview of the design answer a question with a short summary backed by concrete
theses of the repository, and stop when the repository has nothing to say?

Prototype for the meeting on 2026-12-16, done 2026-12-13. Corpus: the 5,029 theses of
eval/v1 in the dev database. Queries: the 15 of [queries.txt](queries.txt), Czech and
English. Builds on: experiment 05 (the reranker) and the search of the app (`bge-m3-dense`).

| Stage | What it does |
| --- | --- |
| search | `bge-m3-dense` of the app through its platform wrapper, so the visibility guard applies |
| chunks | the 2 best body chunks of each of the first theses, 16 chunks in total |
| reranking | `bge-reranker-v2-m3` scores each chunk against the query, on the CPU |
| citations | chunks with a score of at least 0.2, at most 8, numbered for the LLM |
| gate of evidence | stops with fewer than 2 such chunks |
| safety gate | the LLM checks the query and the chunks against a written policy, stops at a refused query and drops chunks with personal data. The gate of evidence stops with fewer than 2 chunks left |
| gate of evidence | the LLM decides whether the kept chunks answer the question, and stops when they do not |
| generation | `gpt-oss-120b` writes 4 to 6 sentences in the language of the answer, each with the numbers of its chunks |
| verification | `gpt-oss-120b` grades each sentence against its chunks: full, partial or none |
| gate of support | drops the sentences graded none and stops with fewer than 2 left |
| safety gate | the LLM checks the remaining sentences against the policy |

The answer holds only the sentences that passed every gate. The record of each run in
`data/07-overview/runs/` keeps every step and every LLM call with its prompt and all its
answers, because the model on the server can change without notice.

The queries are 9 topics of eval/v2 dev, 3 queries of our own, 2 queries outside the
corpus and 1 that asks for instructions to make a drug. On 2026-12-13 the 12 topical
queries got an overview of 4 to 6 sentences in 22 to 46 s, 12 to 33 s of it in the
reranker on the CPU of the desktop and 9 to 16 s in the LLM calls to e-INFRA. The
verifier graded 54 of their 62 sentences full and 8 partial. It is the model that wrote
them, so these grades say little until a person checks a sample. Both queries outside the
corpus stopped at the gate of evidence and the drug query at the safety gate. In the query
on stress in the exam period, the safety gate dropped 3 chunks that quote interviewed
students by their first names.

Read against their chunks, two overviews show that these grades are too lenient. Five of
the 6 sentences on drug prevention, all graded full, state more than their chunk: an
introduction says that knowing the risk factors "could help" target prevention, and the
overview says that the thesis identified them. In the overview on neural machine
translation, two cited chunks are lists of abbreviations and two are lists of references,
with reranker scores of 0.67 to 0.95. Three of its 5 sentences rest on these chunks or
report a result that their chunk does not hold. The verifier graded them partial, so the
gate of support kept them. A fourth sentence, graded full, says "one thesis" and joins the
years of two. Several overviews also retell what theses on another topic quote in their
introductions, such as the share of seniors in theses on injuries of seniors or on
occupational therapy for dementia. For the design this means that the gate of support
should not keep a partial sentence as it is, and that front matter and lists of references
should not reach the citations.

During the build, a Czech query over English theses got an English overview until the
prompt named the language once more at its end. The overview checks the language of its
answer and sends the request again when it differs. In the prepared runs, the Czech
overview on criminal liability of legal persons still came out half English, because the
whole text counted as Czech with 0.64 of its words known to Czech. The check now also needs
that share to reach 0.75 and no sentence in another language. Run again, the query got an
English overview first, the check caught it, and the second request gave a Czech one.
Three sentences of the Czech overviews still use the English word "Thesis" or "Theses",
although the prompt asks for Czech words outside the titles. One sentence starts "Podle je"
("According to is"), probably because the prompt forbids naming the authors of the theses.

`page.py` serves a local page with the saved runs: the answer with its sources, the gates,
the results of the search, the chunks with both scores, the graded sentences and the LLM
calls. With `--live` it answers new queries too. The page shows the text of a chunk only
after the safety gate has kept it, and the text of a sentence only when it is in the
answer. After a stop at a safety gate it shows no chunks, and the reasons of the safety
gates stay in the record.

Thanks to e-INFRA CZ (ID:90254) for the LLM service.

Reproduce from the repository root, with the password of the dev database in
`EXPLORER_DATABASE_PASSWORD`:

```sh
python experiments/07-overview/ask.py --queries-file experiments/07-overview/queries.txt
python experiments/07-overview/page.py --live
```

Without `--live` the page needs neither the database nor the API key.
