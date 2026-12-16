# Experiment 02: evaluation set

Which fixed corpus, queries and relevance judgments let us compare search setups with each
other and with the current DSpace search? The experiment builds the versions of the set in
[eval/](../../eval/README.md): the pilot `v0`, `v1` and `v2`.

v0 done 2026-09-24, v1 done 2026-10-13, the human check of layer 2 postponed, v2 in
preparation, v3 planned. Corpus: 592 theses (v0), 5,029 (v1), 4,790 (v2). Builds on:
experiments 01 and 04. LLM: `gpt-oss-120b` on e-INFRA CZ.

| Query type | Queries | Written from | Tests |
| --- | --- | --- | --- |
| `title` | 154 | the original and the translated title | the obvious case, easy for BM25 |
| `about-short` | 114 | title, keywords and abstract, by the LLM | a short query as typed into a search box |
| `about-sentence` | 158 | the same, by the LLM | a natural question, search by meaning |
| `detail` | 160 | a passage from the body, by the LLM | the value of the full text |
| `topic` | 6 × 2 | the list of sampled departments, by hand | graded relevance of many theses |

The corpus draws 25 whole departments of six faculties (MFF, FF, PřF, 1. LF, PF, FSV) with
20 theses each and adds the theses of experiment 01. Theses of one department overlap in
topic, so a search can confuse them, which a thin sample of the whole university would not
offer. Known-item queries exist for 80 target theses, each in Czech and English; in 311 of
the 586 the query language differs from the language of the thesis. The LLM comes from
a different model family than the embedding models compared, and every raw answer is
stored with its prompt.

Metadata stands in the thesis text word for word: BM25 finds a thesis by its title at
rank 1 in 93 of 100 cases, and by the first words of its abstract in the other language in
22 of 30. Queries copied from metadata therefore test neither search by meaning nor search
across languages. A first limit of 50 % title words removed natural questions on which BM25
is strong and would have inflated the advantage of semantic search; the final limit drops
only near copies of the title (above 80 %). Even so the pilot set is easy: BM25 alone finds
90 % of the targets in the top 10, and version v1 needs a larger or denser corpus.

For the 6 topics, the top 20 of the seven setups of experiment 03 pooled 276 theses (38 to
63 per topic), which covers the whole top 10 of every setup. The LLM graded 16 of them as
relevant, 49 as partially relevant and 211 as not relevant; the topic on neural machine
translation got no relevant thesis at all, although the corpus holds 24 theses of the
institute of formal and applied linguistics. A blind sample of 30 pairs for a human check
is prepared in `data/eval-v0/validation.md`; until it is graded, topic scores rest on the
LLM alone.

Version v1 keeps all theses of v0, so their queries stay valid, and adds 4,437 theses of
120 departments drawn from all 17 faculties of the full harvest (experiment 04): a
department with probability proportional to its size, at most 40 theses from one, only
theses marked as defended or without a recorded outcome, with an open body text of at
least 20 KB. The 80 targets of v0 keep their 586 queries, and 120 targets from the new
part add 892, so v1 has 1,478 known-item queries. Of the 25 topics, 6 come from v0 and 19
were written for the drawn departments, so that every faculty has one. Their description
of relevance was first in English and used terms a non-expert grader could not judge by,
so it is written in plain Czech, and the LLM judged against the same Czech text.

The top 10 of the 14 setups of experiment 05 and of the two DSpace runs pooled 1,172 pairs
of topic and thesis (1,033 distinct theses) for the 25 topics. The LLM graded 703 as not
relevant, 314 as partially relevant and 155 as relevant, and none as relevant for neural
machine translation or for pressure ulcers. 883 theses of the corpus (18 %) have no
abstract in DSpace, so a grader sees only their title and, for 414 of them, keywords. A
blind sample of 150 pairs of all 1,172, 50 for each LLM grade, waits on a local page for a
person to grade (`topics.py sample` writes it, the key N marks a pair that cannot be
decided).

The human check is postponed until these weaknesses of v1 are settled:

- Relevance is judged from the title, keywords and abstract alone. A thesis that treats the
  topic in one chapter gets too low a grade, which favours setups that match abstracts over
  setups that find passages in the full text. Two remedies: show the two or three passages
  of the thesis that match the topic best, and take a missing abstract from the body text,
  where it usually stands on one of the first pages.
- 883 theses (18 %) have no abstract in DSpace and are judged by their title and, for 414
  of them, keywords. Some abstracts are damaged: HTML entities in those of 131 theses, a
  lost letter (ř as Z) in 2, page numbers and headers copied from the PDF.
- Claude wrote the topics from the list of departments, not users, and two topics have no
  relevant thesis.
- The pool holds only what some setup put into its top 10, so recall is unknown, and a new
  setup brings unjudged theses that must be judged before its topic score counts.
- The sample takes 50 pairs per LLM grade, while 60 % of the pool has grade 0, so its
  agreement has to be reweighted to stand for the pool.
- One grader without expertise in most of the fields checks the judge, and the model of the
  judge is not pinned on e-INFRA.
- Experiment 05 chose the number of summed chunks on the same topics, which need a set of
  their own for such choices.

Version v2 has a dev part to choose settings on and a test part to measure them, because
experiment 05 chose the number of summed chunks on the topics and known-item queries it
reported. The dev part takes all 1,478 known-item queries and the 25 topics of v1. The
corpus is that of v1 without 233 theses that have no abstract in the metadata or in the
text, and without 6 records for which another record of the same thesis stands: a master's
or doctoral thesis that a rigorous thesis grew from, and a failed attempt at a defence
(`groups.py`). DSpace cuts half of the abstracts after about 1,300 characters.
`abstracts.py` completes 3,231 of them from the thesis text and takes 1,237 missing ones
from under their heading in the text. Some faculties put the abstract at the end of the
thesis. The other 682 cut abstracts are worded differently in the text and stay cut. The
script also removes HTML entities, title pages and keywords that DSpace copied into an
abstract. It leaves a heading such as "English summary" at the start of 12 abstracts of
11 theses, and 4 theses keep a German abstract in the English field, as DSpace has it.

The test part of v2 has 200 new targets, 100 Czech, 60 English and 40 Slovak theses, with
the query types of v1 in Czech and English (`generate_v2_queries.py`). Queries in Slovak
would need a checker who reads Slovak well, so the LLM wrote none. For a query of the type
`exact`, the LLM proposed up to five candidate terms for each target. A term counts when
it stands in the text of the target, in no other thesis of the corpus and in at most three
theses of the whole university, so that the query stays good over all of them (v3). Of the
400 targets, 161 keep a term, mostly a name or a code typed alone, which makes 115 queries
without a language. Of the other candidates, 956 stood in other theses of the corpus and
226 in more theses of the university. The chosen terms were checked in their theses: two
names of patients of a sanatorium, taken from archive files, and four terms the PDF or the
thesis spelled wrong are left out, and so are citations and footnote numbers.

| Query type in v2 | dev | test | Written from | Example |
| --- | --- | --- | --- | --- |
| `title` | 394 | 396 | the original and the translated title in DSpace | Vliv užívání elektronických cigaret na zdraví dutiny ústní |
| `about-short` | 288 | 302 | title, keywords and abstract, by the LLM, in Czech and English | sale of unused churches |
| `about-sentence` | 396 | 398 | the same | Jaký vliv mají lysolipidy na propustnost a strukturu rohové vrstvy kůže? |
| `detail` | 400 | 400 | a passage from the body, by the LLM, in Czech and English | strategické předčasné volby v Makedonii 2014 |
| `exact` | 94 | 70 | a term only the target holds, picked by the LLM from the abstract and two passages and checked by the script, mostly without a language | NIH BWP |
| `topic` | 25 × 2 | 50 × 2 | Claude, for the departments of the corpus, relevance described in plain Czech | prevence užívání návykových látek u dospívajících |

Claude wrote the 50 topics of the test part like those of v1, for the departments of the
corpus: at least two for each faculty and up to seven for the largest. They avoid the
subjects of the dev topics, but some of their relevant theses are partly relevant to a dev
topic, for example rehabilitation after a knee injury next to physiotherapy for low back
pain, so the two parts share a few judged theses. A search for the words of each topic in
titles, keywords and abstracts found at least three theses that are likely relevant.

The dev topics are judged again, because their abstracts changed. The pool takes the top 10
of the 16 runs of experiment 05, read as runs of v2: a record of a group counts as its
representative, and a thesis outside the corpus drops out before the cut, so the next one
moves up. That gives 1,154 pairs (v1: 1,172). The judge sees abstracts up to 4,000
characters (v1: 1,500), which cuts 1 % of the abstracts of v2 instead of 30 %, and
answers at temperature 0 (v1: 0.3). It graded 664 pairs as not relevant, 322 as partially
relevant and 168 as relevant. Of the 1,120 pairs judged in both versions, 89 % keep their
grade, and the most common change raises 0 to 1 (63 pairs). Four topics have no relevant
thesis. Neural machine translation and pressure ulcers had none in v1 either. The only
relevant thesis of v1 on the protection of an employee at dismissal has no abstract and
left the corpus. The only one on the New Testament parables, whose abstract the judge of v1
saw whole, got grade 1 when it was judged again. A blind sample of 150 pairs, 50 for each
LLM grade, is ready for a human check on the page `data/eval-v2/validation-dev.html`. The
check is postponed to the version over the whole university (v3), because the grader
lacks expertise in most of the fields and v3 needs a check of its own. In the 30 pairs
graded so far, the person and the LLM gave the same grade 24 times, too few pairs to rely
on. `topics.py agreement` prints the agreement on the sample and reweighted to the share of
each grade in the pool, and in how many pairs of the sample the LLM grades higher and
lower than the person, with the p-value of a sign test. Checked judgments stand if the
weighted kappa reweighted to the pool is at least 0.6, and if the sign test does not show
that the LLM grades higher, or lower, more often than chance would (p of at least 0.05).
Otherwise the part is judged again with a changed prompt. The sign test counts the pairs
of the sample without reweighting. Where the LLM gave grade 0, the person can only grade
higher, and 58 % of the pool has grade 0: if the LLM erred equally often at each grade,
and both ways at grade 1, the reweighted share of lower LLM grades would be 71 %. Both
limits were set on 2026-11-17, when 30 of the 150 pairs had been graded.

Reproduce v0: `build_pilot_corpus.py`, `generate_queries.py` and `topics.py add`, then the
setups of experiment 03, then `topics.py judge` (needs `EINFRA_API_KEY` in `.env`). The
blind sample of v0, `data/eval-v0/validation.md`, came from the judge step of that time
and stays as it is. For v1
the same scripts run with `EVAL_VERSION=v1`, `build_v1_corpus.py` in place of the first,
and the setups of experiment 05, then `topics.py sample` and, with the saved grades,
`topics.py agreement --grades validation-grades.json`. For v2, so far: `abstracts.py`,
`groups.py`, `build_v2_corpus.py`, `generate_v2_queries.py`, `topics.py add`,
`topics.py judge --part dev` and `topics.py sample --part dev` with `EVAL_VERSION=v2`.
Before a new setup is scored on the dev part, `topics.py judge --part dev --runs <run>`
judges the theses of its top 10 that have no judgment yet.

## Plan of v3

Agreed on 2026-12-13. Version v3 measures search over the whole university. Its corpus is
every thesis that the index of the whole university holds, one record per group of
`groups.py`, with the last defended record as the representative. Of the 167,082 theses of
experiment 04, 157,252 have an open body text of 1 KB or more. The scripts of v2 accept v2
only, so v3 gets its own, which read the catalog and the texts of the deployment
`config/deployment/full.toml`.

v3 keeps the 400 targets of v2 with their known-item queries, 1,572 in `dev` and 1,566 in
`test` before the check below, so the same queries can be scored over 4,790 theses and over
the whole university. A target that does not represent its group in v3 is replaced by the
representative, and its `detail` and `exact` queries stay only if their passage or term
stands in the text of the representative. An `exact` query stays only if its term stands in
no other text of the corpus. v2 allowed up to three theses of the university, and in v3
a second thesis with the term would be a second right answer.

The targets of v2 over-represent English and Slovak theses (135 and 63 of 400, against 13 %
and 3 % of the theses marked as defended or without a recorded outcome that have a text of
20 KB or more), doctoral theses (56, against 9 %) and the Faculty of Mathematics and
Physics (52, against 8 %). They under-represent bachelor's theses (113, against 43 %). So
`test` adds 200 new targets drawn from those theses that also have a translated title and an
abstract in the metadata, 126,932 in experiment 04, without the targets of v2 and the other
records of their groups. A script will sort the candidates by language, faculty, type and
decade, pick a random start and take every k-th thesis. Each of the four then keeps its
share among the candidates on average, and the first keys come closest. A stratum for every
combination would not work, since there are more combinations than targets. The candidates
are not the university: bachelor's theses lack an abstract more often and make 34 % of
them. The score of the new targets is reported apart from the targets of v2. `abstracts.py`
completes a cut abstract from the text, as in v2, and the new targets get the query types of
v2 test in Czech and English from the same prompts: about 1,500 queries (v2 test had 1,496
without `exact`), and fewer `exact` ones than in v2 under the stricter rule.

`dev` keeps the 25 topics of v2 dev with their judgments, and `test` takes the 50 unjudged
topics of v2 test. They were written for the departments of the v1 corpus, with at least
one dev topic and two test topics for every faculty. Over the whole university most topics
have more relevant theses, and the four dev topics without a relevant thesis may get some.
New pairs come from pooling the top 10 (`dev`) and the top 20 (`test`) of every setup that
`explorer-eval` can run over the whole university at that time, `bge-m3-dense` at least, and
of the DSpace search with the syntax escaped (experiment 05). The DSpace run keeps only
theses of the corpus, as before, and writes a member of a group as its representative.
`test` gets the deeper pool, because it is frozen and later setups bring theses it does not
hold. Each pooled setup has its whole top 10 judged, whatever the size of the corpus.
Recall@100 is left out of the tables of v3 topics, although `score.py` still writes it: over
the whole university a topic can have hundreds of relevant theses, and no pool the judge can
afford finds them all. The judge is that of v2: `gpt-oss-120b`, the same prompt, abstracts
completed by `abstracts.py` and cut at 4,000 characters, temperature 0. A pooled thesis
without an abstract is judged by its title and keywords, and the share of such theses is
reported.

The supervisor agreed on 2026-11-29 that a check by the student is enough. The student
grades a blind sample of 150 pairs of `test`, 50 for each LLM grade, on the page that
`topics.py sample` writes, and marks with "?" a pair that the title and abstract do not
decide. The judgments stand under the limits set for v2 on 2026-11-17: a weighted kappa of
at least 0.6 reweighted to the pool, and a sign test with p of at least 0.05. Otherwise the
pool is judged again with a changed prompt. `dev` has the same judge and prompt, so the
check stands for both parts and replaces the one postponed in v2. The 30 pairs of v2 dev
graded so far stay a trial.

The groups come from the catalog of the whole university, so the new targets and their
queries can be made after the texts are extracted, and they are fixed before any run.
`corpus.txt` and the pool follow the import of the vectors. A target or a term that the final
corpus changes is checked again then, before the judge and the check. `test` is frozen when
the check passes, before its first result is reported, and `dev` stays open as in v2. The
new targets take about 600 LLM calls (three per target, about an hour at the rate of v2).
Counting the exact terms in all texts takes tens of minutes. The judge grades 4,000 to 5,000
pairs at most in about 70 minutes (v2 judged 1,154 in 17). Grading 150 pairs takes a person
about three hours.

`generate_v3_queries.py` wrote the known-item queries of v3 on 2026-12-14, over a corpus of
158,091 theses: the public records that stand for their group and have a stored text. The
targets of v2 lost 51 of their 164 `exact` queries, because the term stands in one or two
other theses of the corpus. 8 of the 18 replaced targets lost both `detail` queries,
because the text of the representative does not hold the passage. The title queries take
the titles of the catalog, which no longer stores HTML entities such as `&quot;`, and two
replaced targets got the titles of their representative. The new targets got 1,521
queries, 53 of them `exact` for 52 targets. Of their 790 candidate terms, 666 stand in
another thesis. `dev` has 1,540 known-item queries, `test` has 3,052.

The script also writes `corpus.txt` into both parts, the 158,091 theses the queries were
checked against, and `groups.txt` with the 13,976 records of 6,939 groups. A rerun on
2026-12-15 found the same corpus and left the queries as they were. The corpus is written
earlier than the plan says, so that the search of DSpace can run on `dev` (experiment 05)
before the index of the whole university exists. When the catalog or the stored texts
change before the index is built, a rerun writes the corpus and the queries again together.

A run over the index of the whole university can rank a member of a group, which the
corpus leaves out. `represent_groups.py` writes such a run of another experiment again with
each member as the record that stands for it, without repeats and without theses outside
the corpus, as eval/README.md asks. Experiment 05 uses it for the exact search of
experiment 08.

The semantic search scores MRR@10 0.673 on v3/dev against 0.894 on v1. Of the 1,417 queries
that both hold with the same text and target, 359 find their target first on v1 and not on
v3/dev. In 358 of them every thesis above the target is one that v1 does not hold.
`sample_misses.py` draws six queries of each type whose target is not first and writes the
target with at most three theses above it to data/eval-v3/misses/. Claude Code read their
abstracts and judged each thesis above a target. Of the 82, 9 answer the query as well as the
target and 2 more come from the target's author. 9 of the 30 queries have one of these 11
above the target, 6 at the first place. 4 of the 9 are `detail` queries, three of them because
one fact fits several theses. The other 71 are worse answers, 21 of them on the same narrow
topic, and none above the target of an `exact` query is related to it. Weighted by the misses
of each type in the whole run, about 28 % of the misses have an equal answer or a thesis of
the same author at the first place, a rough figure with six queries per type. A single
relevant target per query thus explains only a part of the drop. The sample also holds two
pairs of records with one title, department and first name of the author, a thesis and
a rigorous thesis, which no group joins, because the surname differs and a group joins
records by title and author.

Thanks to e-INFRA CZ (ID:90254) for the LLM service.
