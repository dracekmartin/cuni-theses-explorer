# Experiment 07: AI overview

Can the overview of the design answer a question with a short summary backed by concrete
theses of the repository, and stop when the repository has nothing to say?

In progress, 2026-12-13. Corpus: the 5,029 theses of eval/v1 in the dev database. Queries:
ad hoc, Czech and English. Builds on: experiment 05 (the reranker) and the search of the
app (`bge-m3-dense`).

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

First runs, 13 of them on 7 ad hoc queries: a finished overview takes 29 to 47 s on the CPU
of the desktop, 15 to 30 s of it in the reranker (about 1 s per chunk) and 8 to 14 s in the
LLM calls. Two queries outside the corpus ("recept na svíčkovou omáčku", "who was the best
student in my class") stopped at the gate of evidence. A Czech query over English theses got
an English overview until the prompt named the language once more at its end. The overview
now checks the language of its answer and sends the request again when it differs. Czech
overviews still call a thesis "Thesis" now and then, although the prompt asks for Czech
words outside the titles.

Thanks to e-INFRA CZ (ID:90254) for the LLM service.

Reproduce: `python experiments/07-overview/ask.py "<query>"` from the repository root, with
the password of the dev database in `EXPLORER_DATABASE_PASSWORD`.
