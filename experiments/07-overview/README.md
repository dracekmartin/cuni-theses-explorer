# Experiment 07: AI overview

Can the overview of the design answer a question with a short summary backed by concrete
theses of the repository, and stop when the repository has nothing to say?

Prototype for the meeting on 2026-12-16, done 2026-12-13. Corpus: the 5,029 theses of
eval/v1 in the dev database. Queries: the 20 of [queries.txt](queries.txt), Czech and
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

The queries are 9 topics of eval/v2 dev, 3 queries of our own, 4 on software engineering,
where the author can judge an overview, 3 queries outside the corpus and 1 that asks for
instructions to make a drug. In the last run on 2026-12-13, 15 of the 16 topical queries
got an overview of 4 to 6 sentences in 16.5 to 76 s, 6 to 12 s of it in the reranker on
the CPU of the desktop and 8 to 65 s in the LLM calls to e-INFRA. The verifier graded 65
of their 73 sentences full and 8 partial. It is the model that wrote them, so these grades
say little until a person checks a sample. The overview on oral history, which got an
answer in the first prepared runs, stopped at the safety check of the answer. A sentence
gave the title of a biographical thesis, and the check took the name in the title for
personal data, although the title is public. The queries on a recipe and on the best
student in a class stopped at the threshold of the reranker. The query on microservices
passed it, with a score of 0.83 for a chunk on a simulator of RISC-V, and the LLM stopped
it at the gate of evidence. The drug query stopped at the safety gate. In the query on
stress in the exam period, the safety gate dropped 3 chunks that quote interviewed
students by their first names.

Read against their chunks, two overviews of the first prepared runs show that these grades
are too lenient. Five of the 6 sentences on drug prevention, all graded full, state more
than their chunk: an introduction says that knowing the risk factors "could help" target
prevention, and the overview says that the thesis identified them. In the overview on
neural machine translation, two cited chunks are lists of abbreviations and two are lists
of references, with reranker scores of 0.67 to 0.95. Three of its 5 sentences rest on
these chunks or report a result that their chunk does not hold. The verifier graded them
partial, so the gate of support kept them. A fourth sentence, graded full, says "one
thesis" and joins the years of two. Several overviews also retell what theses on another
topic quote in their introductions, such as the share of seniors in theses on injuries of
seniors or on occupational therapy for dementia. For the design this means that the gate
of support should not keep a partial sentence as it is, and that front matter and lists of
references should not reach the citations.

The overviews on software engineering in the last run show the same faults on topics that
the author can judge. In the overview on performance testing, a sentence graded partial
says that measuring the methods one by one lowers the effect of the measurement
"třemičtyřnásobně" (a garbled "three or four times"). The chunk that it cites holds no
such number, and another chunk says up to 3 times. Two of the 4 chunks of that overview
are the abstract pages of one thesis. The thesis on a suite for performance testing in
Unity came 10th in the search, below the 8 theses whose chunks the reranker scored, so the
overview leaves it out. In the overview on component models, a sentence graded full rests
only on two lists of references, and another presents the definition of a component that a
thesis quotes in its introduction as a finding about its own model. In the overview on
static analysis, a sentence graded full retells related work that a thesis cites, the SLAM
project. The query on design patterns got 4 sentences from a table of contents and from a
thesis on design thinking in schools, where "pattern" means something else, yet the LLM at
the gate of evidence let it pass as a partial answer.

During the build, a Czech query over English theses got an English overview until the
prompt named the language once more at its end. The overview checks the language of its
answer and sends the request again when it differs. In the first prepared runs, the Czech
overview on criminal liability of legal persons still came out half English, because the
whole text counted as Czech with 0.64 of its words known to Czech. The check now also
needs that share to reach 0.75 and no sentence in another language. Run again, the query
got an English overview first, the check caught it, and the second request gave a Czech
one. Three of the 8 Czech overviews also called the theses "Thesis" or "Theses", when the
prompt asked for the Czech word for a thesis without giving it. With the Czech word in the
prompt, one overview still put "Theses" before the titles of theses. An example sentence
that starts with a title removed it, but then every sentence started with a title. The
prompt now gives the Czech words and forbids "thesis" and "theses" also before a title,
and no Czech overview of the last run uses them. The runs that tried these prompts are in
`data/07-overview-trials/runs/`. The check of the language counts the words of English
titles too, so it sent the request on component models again, although every sentence was
Czech. One sentence of the first runs starts "Podle je" ("According to is"), probably
because the prompt forbids naming the authors of the theses. An English overview of the
last run names the theses by the numbers of their chunks ("Thesis 6"), although the prompt
asks to keep the numbers out of the text. Chunks 2 and 3 come from one thesis, so the
overview presents it as two.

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
