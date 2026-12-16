# Experiment 06: maps of the corpus

How can the theses be shown as an interactive map and a graph of topic similarity, with
filters and a generated explanation of why two theses are similar, and what should decide
which theses are neighbors?

Prototypes done, 2026-12-14. Corpus: the 5,010 public theses of eval/v1 that have chunks
in index build 1 of the dev database (BGE-M3, chunks of 1,000 characters). Topics:
eval/v1. Builds on: experiment 05. Hardware: desktop, Ryzen 5 7600X (6 cores), no CUDA.

Four prototypes came out, each one file in `data/06-maps/` that opens without a server:

- `map-v1.html`: a topic map of the 5,010 theses, with 96 topics and 16 areas named by
  `gpt-oss-120b`, a search over the titles, and filters by faculty, type, language and
  year.
- `neighborhood.html`: a thesis with its 10 nearest theses by three representations, and
  45 edges explained from their chunk pairs, 15 of them from three theses chosen by hand.
- `bridges.html`: a matrix of the neighbor edges between the 17 faculties against a random
  model, each pair of faculties with the topics it joins and one explained edge.
- `language-map.png`: map v1 by the language of each thesis, next to a test of BGE-M3 on
  the Czech and the English abstract of one thesis.

For the design it follows that the mean of the chunk vectors of a thesis is enough for the
map: no other representation does clearly better on the topics, and it needs no model. An
explanation of a pair of theses needs a check of each claim. Of the 575 claims of
`gpt-oss-120b` about the 30 sample edges and the 127 bridges, 292 held for both theses,
and most of the others held for one thesis only.
BGE-M3 finds the abstract of the same thesis in the other language in 98.6 % of cases, but
among the next neighbors it prefers its own language, English texts more than Czech ones.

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
most unjudged neighbors, 49%. The judged theses came from the top 10 of 16 search runs, 14
of them over chunks, so part of the gap may be relevant neighbors that nobody judged.
Among its judged neighbors, the title with the abstract has the highest share of relevant
ones, 0.87 against 0.86 for the chunk mean.

`chunk-pairs-raw` finds 3.1 points more relevant neighbors than the chunk mean, with an
interval from −1.2 to 6.9, which is no clear gain. In 4.3% of its edges a declaration of
authorship or an acknowledgement makes the best pair. Subtracting the mean halves that to
2.3%, but costs 4.0 points of relevant neighbors (interval 0.8 to 7.1).

For the prototypes the map takes `chunk-mean`. No other representation does clearly
better on the topics, it covers the theses without an abstract, and it needs no model. At
1.4 texts per second, the titles and abstracts of the whole university (about 165,000
theses) would take about 33 hours on this CPU. The chunk pairs stay for the explanations
of edges, because they store the three best chunk pairs of each edge.

## Map v1

`data/06-maps/map-v1.html` is one file of 4 MB that opens in a browser without a server.
The scripts of the map are inside it. Only fonts and two stylesheets come from the
internet, and with them blocked the map works the same with the fonts of the browser.
The map shows the 5,010 theses as points with topic labels in two layers: 16 areas at
first, 96 topics after zooming in. The search box looks in the titles. The colors
switch between topics, faculty, thesis type, language and year, and a click on a color
in the legend selects its theses. Dragging over the histogram selects a range of years.
A point shows its title, faculty, type, year and language, with no names of people, and
a click opens the thesis in DSpace.

`topic_map.py` lays out the neighbor graph of `chunk-mean` with UMAP, each thesis with its
14 nearest neighbors, in 5 dimensions for clustering and in 2 for the picture (under 30
s). HDBSCAN, run by BERTopic, finds 96 topics of 15 to 98 theses (median 31) in the 5
dimensions and leaves 1,322 theses (26%) in no topic. They stay grey on the map. Ward
linkage of the topic centers merges the topics into 16 areas. `gpt-oss-120b` names each
topic from its 10 most typical words (c-TF-IDF over titles and abstracts), its three
largest faculties and the 8 titles nearest its center, and then each area from the names
of its topics. The 112 requests took less than a minute. The answers are in
`data/06-maps/llm/topic-labels/`, next to those of a first run.

Most names fit the titles, such as "Alkaloidy Amaryllidaceae a neuroaktivita" or
"Essenciální zařízení a soutěžní právo". Some are clumsy ("Povodní a podzemních vod"),
two topics of one area get nearly the same name ("Kondice, hmotnost a výkonnost" and
"Kondiční výkonnost sportovců"), and some topics fall into an area that does not suit
them, such as "Motivace a odměňování v sociálních službách" under education. The first
run gave the model only words that occur in at least three topics, and its names were
vaguer, such as "Essence a regulace soutěže" for the same topic of competition law. In
39 of the 96 topics no faculty has two thirds of the theses. The layout is a ring:
pharmacy and biochemistry at the top, medicine and rehabilitation on the right, the
natural sciences on the left, education in the middle, and law, the social sciences and
the humanities at the bottom.

Nine theses lie far from all others. In the three checked, the text from the PDF is only
stray characters, probably because the fonts of the PDF have no map to Unicode. The
vectors of the nine are alike because of this text. The first view of the map leaves
them out, and zooming out shows them.

## Neighborhood and explanations of edges

`data/06-maps/neighborhood.html` is one file of 4.1 MB that opens in a browser without a
server and without the internet. It shows a thesis in the middle and its 10 nearest theses
around it, closer the more similar. Blue neighbors come from the faculty of the thesis in
the middle, orange ones from another faculty. A click on a neighbor shows why the two
theses are similar, and a double click walks to it. A search box over the titles and a
back button help to move around, and all 5,010 theses can be walked. A switch shows the
neighbors by the chunk mean, by the title with the abstract, or by the chunk pairs, whose
scores have another scale than the cosines. By the chunk pairs, a thesis on the evaluation
of teachers in kindergartens has two theses on the evaluation of health care staff among
its 10 nearest, and by the chunk mean it has none. The page draws with sigma.js 4.1 on
graphology 0.26. Both libraries are pinned by their SHA-256 and copied into the page.

A static page cannot call the LLM, so `explain_edges.py` explains edges in advance. The
first 30 are the edges of six sample theses, one random thesis with at least 20 chunks
from each of the six largest faculties, to their five nearest neighbors by `chunk-mean`.
Of the 30 edges, 14 lead to another faculty and 4 to a thesis in another language. Each
edge gets 5 chunk pairs. A chunk of A comes first when its best match in B beats its mean
best match over the 100 nearest theses of A by the most, and it brings its best chunk of
B, each chunk of B once. The declarations and acknowledgements that `chunk_pairs.py` marks
are left out. The cosines of the 150 pairs run from 0.54 to 0.89, with a median of 0.73.

`gpt-oss-120b` sees only the chunk pairs, not the titles. It names up to four aspects
that both theses share, each with the pairs it rests on. Then it checks every aspect
against the cited passages, for each thesis separately, and the page lists an aspect as
shared only when it holds for both. The 145 requests took about 3.5 minutes. The answers
are in `data/06-maps/llm/explanations/` and `data/06-maps/llm/checks/`. The page and
`data/06-maps/explanations.json` hold passages of the theses, among them a title page with
names of people, so they stay in `data/` and are not for sharing.

| Aspect | Named | Held for both theses |
| --- | --- | --- |
| topic | 56 | 31 |
| method | 20 | 8 |
| data | 20 | 12 |
| domain | 19 | 11 |
| all | 115 | 62 |

Every edge kept at least one aspect, and 23 of the 30 kept two or more. The held aspects
are concrete, such as that both theses describe how the ion balance (Na+, Ca2+, K+, H+)
breaks down during ischemia and reperfusion. Of the 53 aspects that failed, 46 hold for
one thesis only: the model takes what one passage says and claims it for both. The other 7
hold for neither. In one of them the model said that both theses collect data by
interviews with headteachers and by questionnaires for teachers, while one thesis has only
the interviews and the other only the questionnaires. Claims about the method fail most
often, 12 of 20. The same model writes and checks, so the check catches a claim that the
passages do not carry, but not a misreading that both roles share. One of the 150 pairs is
a title page with the name of the supervisor. Its PDF text reads "Podkování" for
"Poděkování", so the net for acknowledgements missed it, and the aspect built on it failed
the check.

The other 15 edges belong to three theses of the Faculty of Mathematics and Physics that
`--theses` names, so that a reader from software engineering can judge the explanations:
a bachelor thesis on refactoring if statements in C# (20.500.11956/192893), a doctoral
thesis on static analysis of PHP (20.500.11956/68903) and a master thesis on testing the
performance of Java applications at run time (20.500.11956/62560). The page opens on the
first of them. Of their 54 aspects, 16 held by the check, against 62 of 115 in the random
sample. Each aspect was also read by hand against its passages: 14 are true, and the
reading agreed with the check on 46 of the 54. The check passed 5 claims that the
passages do not carry, such as that both theses use sampling profilers, but one rejects
them and the other only describes them. As in the random sample, most failed aspects hold
for one thesis only, 32 of 38 by the check. Other failed aspects join two meanings of one
word: the index of a PHP array and the index of a database, a Java agent and an agent of
a simulation, two different classes named `MeasurementContext`. Others rest on formal
text: a list of references, the outline of a thesis, and the title pages of two doctoral
theses with the same supervisor and address. The acknowledgements of these two theses
begin "I would like to thank" and "My thanks also go to", and the net for
acknowledgements misses both.

## Bridges between faculties

`data/06-maps/bridges.html` is one file of 2.8 MB that opens without a server and without
the internet. It shows a matrix of the 17 faculties. An edge joins two theses when one is
among the 10 nearest of the other by `chunk-mean`. Of the 38,460 edges, 16,992 (44 %)
join two faculties, and their median cosine of 0.878 is close to the 0.884 of the edges
inside a faculty. A cell holds the number of edges between two faculties. Its color
compares the number with the one expected if the edges between faculties were joined at
random, each faculty keeping its own number of them. The diagonal holds the share of the
edges of the theses of a faculty that lead to a thesis of the same faculty: 84 % at the
Faculty of Mathematics and Physics, 80 % at the Faculty of Law, 20 % at the Hussite
Theological Faculty. Clustering of the ratios orders the faculties, so the science, the
medical, the theological and the humanities and social faculties form blocks. 127 of the
136 pairs of faculties have at least one edge. The strongest bridges join faculties of
one field, such as the 3rd Faculty of Medicine and the Faculty of Medicine in Hradec
Králové (244 edges, 7.3 times the expected). Others join fields: 449 edges between the
Faculty of Physical Education and Sport and the 1st Faculty of Medicine, 2.7 times the
expected, whose largest topics are physiotherapy and rehabilitation.

A click on a cell lists the pairs of map topics that its edges join, with the theses, and
shows one edge explained as in `explain_edges.py`. The edge comes from the most common
pair of topics with a topic at both ends, and its similarity is the closest to the median
of the cell. No edge is chosen for being the most similar and no list is ordered by
similarity, because the most similar pairs may be copies or two theses of one author. In
the 94 cells with at least 20 edges, the explained edge is more similar than half of the
edges of its cell at the median and than 89 % at most. The 127 edges brought 635 chunk
pairs with cosines from 0.50 to 0.89. `gpt-oss-120b` named 460 aspects, and 230 of them
(50 %) held for both theses, close to the 62 of 115 of the sample edges. No aspect held
for 17 edges, and the rare bridges are more often noise: 4 of the 13 cells with at most
three edges have no held aspect, against 3 of the 43 cells with 100 edges or more. The
only edge between the 2nd Faculty of Medicine and the Faculty of Social Sciences joins a
thesis on the chemoresistance of childhood tumors with an analysis of genres on Czech
YouTube. The model claimed four aspects about YouTube videos for both, and the check
rejected all four, because the passages of the first thesis do not carry them. Other rare
bridges hold. The only edge between the Faculty of Medicine in Hradec Králové and the
Faculty of Law joins a thesis on the attitude of pregnant women to vaccination with a
comparison of the laws on compulsory vaccination of children. Three of its four aspects
held, among them that both cite act 258/2000 Coll. The answers are in the same folders as
those of the sample edges. The page and `data/06-maps/bridges.json` hold passages of the
theses, so they stay in `data/` too.

## Theses in other languages

`data/06-maps/language-map.png` shows map v1 with each thesis colored by its language,
which is the language of its title in DSpace. Of the 5,010 theses, 4,338 are in Czech, 489
in English, 142 in Slovak and 41 in other languages. Most theses in English come from the
Faculty of Mathematics and Physics (116), the Faculty of Social Sciences (110) and the
Faculty of Science (103), and they gather in those parts of the map. Of the 10 nearest
theses of an English thesis by `chunk-mean`, 47 % are in English. If the languages were
shuffled among the theses of each topic of map v1, while each English thesis kept its own,
31 % would be expected, and 19 % for a shuffle within each faculty. The topics come from
the same vectors, so if they split by language, the comparison within topics hides part of
the effect. The title with the abstract gives 46 % against 26 %, and the chunk pairs 52 %
against 30 %. Slovak theses gather a little: 79 of the 1,420 neighbors of Slovak theses
are Slovak (5.6 %), against 61 (4.3 %) expected within topics. BGE-M3 mostly puts them
among the Czech theses on the same topic.

The right half of the figure tests the model without the help of topics. 3,758 theses in
Czech or English have a Czech and an English abstract. 87 others were left out because
DSpace keeps one text under both languages (59) or a text under the tag of the other
language (28). A sample of 250 theses in Czech and 250 in English was embedded with both
abstracts, which took about 12 minutes on the CPU. Each of the 1,000 abstracts looked for
its nearest among the other 999. For 98.6 % of them the nearest is the other abstract of
the same thesis, with a median cosine of 0.864 against 0.623 for the nearest abstract of
another thesis. Language shows in the next neighbors. Every thesis is in the pool in both
languages, so a model blind to language would find half of the next 10 abstracts in the
other language. A Czech abstract finds 59 % of them in Czech, and an English abstract 77 %
in English. Against the 10 nearest theses, at the median, a Czech abstract is 0.009 more
similar to their Czech abstracts than to their English ones, and an English abstract 0.031
more similar to their English ones. The nearest abstract of another thesis has a median
cosine of 0.623 and the 10th nearest 0.559, so for an English text the language is worth
half of that gap. An English abstract prefers abstracts in English more than a Czech
abstract prefers Czech ones. Queries are shorter than abstracts, and the figure does not
show whether the same holds for them. The sample with its abstracts, the vectors and the
numbers are in `data/06-maps/` next to the figure.

## Reproduce

From the repository root, with the dev database running and its password in
`EXPLORER_DATABASE_PASSWORD`, and the key of e-INFRA CZ in `.env` as `EINFRA_API_KEY`:

```sh
uv run python experiments/06-maps/thesis_vectors.py
uv run python experiments/06-maps/chunk_pairs.py
uv run python experiments/06-maps/compare_neighbors.py
uv run python experiments/06-maps/topic_map.py
uv run python experiments/06-maps/explain_edges.py --theses 20.500.11956/192893 20.500.11956/68903 20.500.11956/62560
uv run python experiments/06-maps/neighborhood.py
uv run python experiments/06-maps/bridges.py
uv run python experiments/06-maps/language_map.py
```

The outputs, three examples with the titles of the neighbors included, are in
`data/06-maps/`. `topic_map.py` and `neighborhood.py` need no database, and
`explain_edges.py` and `bridges.py` read only the texts of the chunks of their pairs. A
rerun reads the saved answers of the LLM and sends no request while the topics and the
pairs stay the same. An answer that fails its check, such as one with five aspects, is
asked again and kept in a folder `rejected/`. After three such answers to one prompt the
script stops, and a rerun goes on from the saved answers. `neighborhood.py` downloads the
two libraries of the page once into `data/06-maps/vendor/`. On Windows `topic_map.py`
needs `PYTHONUTF8=1` the first time, when datamapplot downloads its scripts and prints
marks the console cannot show. `language_map.py` reads the database only to choose its
sample of abstracts, and embeds them only when the stored vectors are for another sample.

## Acknowledgement

Computational resources were provided by the e-INFRA CZ project (ID:90254), supported by
the Ministry of Education, Youth and Sports of the Czech Republic.
