# Architecture

How the system is put together and why. Diagrams come from the C4 model in
[workspace.dsl](workspace.dsl), and [diagrams/render.sh](diagrams/render.sh) renders them
into [diagrams/](diagrams/). Choices between alternatives live in
[design decision records](decisions/). Renaming a component here means renaming it in
code and in the thesis text too.

The reasons behind the decisions and the open questions are in the Czech draft
`architektura-nastrel.md` in the
[diplomkaManagement](https://github.com/dracekmartin/diplomkaManagement) repo. Where the
draft and a decision record differ, the record holds.

## 1. Goals and constraints

The system makes the theses of Charles University accessible in three ways, as set by the
[assignment](assignment.md): hybrid semantic and lexical search that works across
languages, an interactive map of the corpus with generated explanations of why two theses
are similar, and an AI overview that answers a question from cited theses. Who uses it
and for what is in the [use cases](use-cases.md).

Quality goals, in the order that decides a conflict:

1. Replaceable and comparable parts: embedding models, search strategies and whole
   search engines can be swapped and compared on a fixed evaluation set (assignment,
   UC11).
2. Simple for users: search and the user interface stay simple. The public interface
   knows only the default setup, and tools for maintainers are not linked from it.
3. Faithful to the source: what DSpace does not publish, the system neither finds nor
   shows. Errata, embargoes and withdrawn theses reach the index (UC10).
4. Reproducible: every result records the evaluation set, the setup, the model revision
   and the index build it came from, so it can be repeated.
5. Fast and affordable: results within a few seconds (UC1), on hardware the university
   can provide.
6. Operable by one person on a single serving node.

Constraints:

- One developer. The system is a prototype ready for deployment: it does not have to run
  in production, but it has to be shown that it could.
- The system uses only self-hosted open source components and academic services, no
  commercial APIs.
- The system indexes full text only where DSpace publishes it openly. Metadata of every
  record DSpace shows publicly is searchable too, as in DSpace.
- No serving node is fixed. Measurements run on the hardware that is available, and each
  measurement names it (chapter 6). Heavy batch jobs (bulk embeddings, evaluation runs
  at full scale, builds of the topic map) run on the MFF HPC cluster, which schedules jobs
  with SLURM and offers GPU nodes. MetaCentrum, scheduled with PBS, is the alternative.
  Light batch work runs on the serving node.
- Languages and stack: Python and TypeScript ([0001](decisions/0001-languages-and-stack.md)),
  Docker Compose ([0002](decisions/0002-containerization.md)). The cluster has no Docker,
  so batch jobs there run the same images under Podman or Apptainer
  ([0005](decisions/0005-batch-jobs-on-the-faculty-cluster.md)).

### Scope of the first version

The rest of this document describes the target design. The first version, the critical
path of the thesis, leaves out the parts below. They come later, as extensions, and the
sections that describe them say so:

- the DSpace searcher, lexical search (BM25), fusion and the reranker (section 4.1, Step
  tree)
- filters, the cache of results and passage selection on request (section 4.1, Searcher
  and platform wrapper, and section 7.3)
- cleaning of abstracts and own text extraction from PDF (section 4.2, Texts and chunks)
- the defence status from the grade, joined variants of supervisors, twin groups and
  errata (section 4.2, Catalog and synchronization)
- the cache of embeddings by the hash of a text (section 4.2, Index builds), the model
  server and database roles that let only the writer of a schema write it (chapter 3)
- the login and the limits of requests (section 7.6)
- reading the manifests of index builds again while the API runs (section 4.2, Index
  builds)

## 2. Context

![System context](diagrams/context.svg)

| Who or what | Relation to the system |
| --- | --- |
| User (student, visitor, teacher) | searches theses, browses the topic map, reads AI overviews in a web browser |
| Operator | watches the outcome of synchronization runs with DSpace and steps in when one reports a problem |
| Maintainer | defines and compares search setups, runs evaluations |
| API client | scripts and other tools using the public API. An MCP adapter for AI assistants is a later idea, outside the current use cases |
| DSpace UK | source of thesis metadata, access status and texts: OAI-PMH in the xoai format and files over HTTPS. Its own search serves as one setup for comparison. DSpace 6.4, read only |
| e-INFRA CZ | academic OpenAI-compatible LLM API for overviews, explanations and relevance judgments in evaluation. For batch work such as relevance judgments, a self-hosted LLM on the faculty cluster can replace it |
| Batch compute | MFF HPC cluster (SLURM, GPU nodes) or MetaCentrum (PBS). The system's own heavy batch jobs run there: bulk embeddings, evaluation runs at full scale, builds of the topic map. Results come back as files |

## 3. Containers

![Containers overview](diagrams/containers.svg)

The containers fall into four groups. The batch tools write the database, and the API
reads it. File storage holds only what the batch tools bring in or work from. The yellow
boxes are configuration: a change there changes what the system does without a change of
code. The overview shows every container and everyone outside the system, but leaves out
some relations whose target already has another arrow. The three views below show every
relation of one part of the system.

Serving queries:

![Containers serving queries](diagrams/containers-serving.svg)

Batch work:

![Containers doing batch work](diagrams/containers-batch.svg)

Evaluation:

![Containers of the evaluation](diagrams/containers-evaluation.svg)

| Container | Responsibility | Technology |
| --- | --- | --- |
| Web UI | search, thesis detail, topic map and overview in the browser. Pages for maintainers and operators are not linked from the public part | TypeScript, React |
| Reverse proxy | HTTPS with the server certificate, static files of the web UI, limits on requests per IP address. Requests go on to the API as plain HTTP inside the server | nginx |
| API | public REST API with a version in the path (`/v1`). The search core, the overview and the explanations run inside it as a library. It sends the topic map as one response per map version. Limits for expensive endpoints and for parallel GPU and LLM work | Python, FastAPI |
| Model server | query embeddings, reranking and sparse weights for the API, the batch tools and the evaluation tool, on a GPU or on the CPU. By default it is our own service: it offers the in-process adapters over HTTP with the same endpoints as TEI. TEI or vLLM can take its place when throughput matters. On the computer of the maintainer and in tests the models can run inside the program instead ([0004](decisions/0004-models-at-query-time.md)) | Python, FastAPI |
| Database | catalog, chunks, indexes, map data and caches | PostgreSQL with pgvector |
| File storage | results of cluster jobs (index builds, map builds) with their manifests, kept for a repeated import, and PDFs for own text extraction. Only the batch tools use it | file system |
| Batch tools | synchronization with DSpace, chunking, index builds and imports, map builds. Cron starts them on the serving node, heavy jobs run on the cluster (SLURM) or MetaCentrum (PBS) ([0005](decisions/0005-batch-jobs-on-the-faculty-cluster.md)) | Python |
| Evaluation tool | runs setups over an evaluation set on the computer of the maintainer or as a job on the cluster, writes TREC runs and scores them | Python |
| Setups | search setups: the step tree of a searcher, its parameters and index builds (section 4.1) | TOML files in the repository |
| Index specs and chunkings | what each index is built from and with which builder (section 4.2) | TOML files in the repository |
| Overview, explanations and map builds | method, gates, LLM and prompts of the overview and of explanations, steps and parameters of map builds (section 4.3) | TOML files in the repository |
| Deployment configuration | what one deployment serves (section 6.2) | TOML file, secrets in environment variables ([0016](decisions/0016-configuration-and-commands.md)) |

Each schema of the database has one writer:

| Schema | Writer | Contents |
| --- | --- | --- |
| `catalog` | batch tools (synchronization, text extraction, records of runs) | theses, versions, metadata, supervisors, twin groups, extracted texts, access status, runs of batch commands |
| `chunks_<chunking>` | batch tools (chunking) | the chunks of one chunking, shared by every index build that uses it |
| `indexes` | batch tools (index builds and imports) | the list of index builds with the spec each started with and its manifest |
| `index_<build>` | batch tools (index builds and imports) | one schema per index build: vectors and their index, lexical postings or sparse weights |
| `artifacts` | batch tools (map builds) | thesis vectors, neighbor graph with the chunk pairs of its edges, versions of the topic map with clusters and labels |
| `cache` | API | search results for a few minutes, overviews, explanations |

The fixed schemas, such as `catalog`, come from numbered SQL files in `explorer.db`, which
`explorer-batch db migrate` applies in order, each in a transaction of its own. An applied
file never changes, a change of a fixed schema is a new file. The schemas
`chunks_<chunking>` and `index_<build>` are made by their writer when it builds them.

The topic map lives only in `artifacts`. The API sends the map of one version to the
browser as one response. A map version never changes, so browsers may cache the response
for a long time.
Cached overviews and explanations record the versions of the theses they cite. The API
drops an entry when one of those theses changed, was withdrawn or lost its public text,
both when it reads the entry and in a periodic cleanup, so the cache keeps a single
writer.

In the first version all programs connect as one database user, and only the code keeps
each schema to its writer. Database roles that enforce the rule and the model server are
later extensions (chapter 1, scope of the first version).

### Code packages

The Python code is a uv workspace. A component gets a package of its own only when it has
heavy dependencies such as torch, or runs as a program of its own. Other components are
folders inside a package. Where the packages live in
the repository and how the workspace is set up is decided in the engineering records
(numbers from 0010).

| Package | Contents | May depend on |
| --- | --- | --- |
| `explorer` | the core library: domain model, catalog and harvest, texts and chunks, indexes and their PostgreSQL backends, the search core with all searchers and steps, model interfaces and HTTP adapters, overview, explanations, reading map artifacts | no other package of the workspace |
| `explorer_models_local` | in-process model adapters with torch, and the model server that offers them over HTTP | `explorer` |
| `explorer_api` | the API program | `explorer`, and `explorer_models_local` only as an optional extra |
| `explorer_batch` | the batch tools, with the map builder (umap-learn, hdbscan, faiss) in the subpackage `explorer_batch.map_builder` | `explorer`, and `explorer_models_local` only as an optional extra |
| `explorer_eval` | the evaluation tool | `explorer`, and `explorer_models_local` only as an optional extra |
| `explorer_search` | the terminal client `explorer-search`, which prints the theses that `GET /v1/search` finds | no package of the workspace, only httpx2 and typer |

The core never imports torch. Programs reach the in-process adapters only through the
registry. `explorer_models_local` announces them by a Python entry point, a standard way
for an installed package to announce its classes, so no package imports it and a program
installed without it still starts. The web UI is a separate TypeScript application, outside the workspace, with
an API client generated from the OpenAPI specification. The terminal client calls the same
API as the web UI. Like the web UI, it reads no deployment configuration and takes the
address of the API from its option `--api`. `uv tool install` installs it alone, and
a test checks the fields that it reads against the specification.

The web UI lives in `web/`. openapi-typescript writes the types of the specification into
`src/api/schema.d.ts`, and `src/api/client.ts` creates the client with openapi-fetch,
a thin layer over `fetch`. With those types, the type check finds a wrong path,
a wrong parameter or a wrong use of a response body. `findTheses` calls `GET /v1/search`
and returns a `SearchOutcome`: the theses best first, a query that the API refused with
400, or a search that is unavailable for any other reason. `SearchResults` shows each
thesis as a card with a link to DSpace, or a message in a status region that a screen
reader announces. While a search runs, the region says so and no list shows, so each
answer is announced. Of two searches in a row, only the answer to the newer one shows,
whichever comes first. The texts of the UI live in `src/texts/`, one catalog
per language (`cs.ts`, `en.ts`) with the keys of the Czech one. The language of the UI
goes to the API as `lang` and sets the language of the page. `src/testing/` builds
made-up theses of a result for the tests in Vitest, which runs the components in jsdom
with Testing Library. Playwright runs the production build in Chromium against the API
from `tests/e2e_api.py` of `explorer-api`, and the preview server of Vite forwards the
requests for `/v1` to it. These tests check the page with axe against WCAG 2.1 at the
levels A and AA before and after a search.

## 4. Components

### 4.1 Search core

The search core is part of the library `explorer`. The API runs it, and so does the
evaluation tool, which calls the platform wrapper directly instead of the search
endpoints. The evaluation therefore measures the same code that serves users.

![Components of the search in the API](diagrams/components-search.svg)

To stay readable, the view leaves out two arrows to the database. The
setup loader reads the index manifests when the API starts and then every few minutes, and
the platform wrapper reads and writes its result cache in the schema `cache`.

| Component | Responsibility | Package |
| --- | --- | --- |
| Search endpoints | REST endpoints for search and for the chunks that show why a thesis was found. Behind a login for maintainers also the list of setups, the choice of a setup and the trace. Everyone else gets the default setup | `explorer_api` |
| Setup loader | reads the setup files when the API starts, checks them against the registry and the index manifests, and builds one searcher per setup. It refuses a setup whose index build is missing or whose query encoder does not match the index manifest. It reads the manifests again every few minutes | `explorer` |
| Registry | names of searchers, steps, index builders, model adapters and the other replaceable parts of the core, each with a version | `explorer` |
| Platform wrapper | runs around every searcher: the query safety check, the query analysis, filters the searcher lacks, the visibility guard, chunks on request, the trace and a result cache for a few minutes | `explorer` |
| Query safety check | stops or limits a query that looks for problematic places in theses, such as personal data. It is a set of small checks chosen by configuration | `explorer` |
| Visibility guard | drops theses the catalog does not list as public now, chunks of older versions of a thesis, and body chunks of a thesis whose text is no longer public | `explorer` |
| PipelineSearcher | the default searcher. It runs the step tree of a setup | `explorer` |
| Query analyzer | turns the query text and the language of the UI into a query: its language with a confidence or no language, lemmas, embeddings. It computes only the embeddings the setup needs | `explorer` |
| Candidate sources | leaf steps: dense vectors, a lexical index, metadata chunks or learned sparse token weights of one index build, or another searcher. A source that needs another form of the query than the analyzer gives, such as sparse weights, gets it from the model adapters itself | `explorer` |
| Ranking steps | fusion, aggregation, passage selection, reranking, filters and routers | `explorer` |
| DSpace searcher | the whole search delegated to the search of DSpace. Other searchers take the same place | `explorer` |
| Model adapters | HTTP adapters of EmbeddingProvider, SparseEncoder and Reranker, which call the model server | `explorer` |

#### Searcher and platform wrapper

Parts are replaced on two levels. A whole search sits behind one interface, the searcher.
The default searcher is built from steps, and each step can be replaced too.

The searcher gets an analyzed query, filters and a limit on the number of results. It
returns ranked theses, each with its id, version and score, optionally with the chunks
behind the match, and a trace. The API, the evaluation tool and the overview call nothing
else. A searcher has to return ranked theses, everything else is optional. It reports its
capabilities (filters, chunks, languages, the index it needs).

The platform wrapper runs the query safety check and the query analyzer once, then calls
the searcher. It also adds what the searcher lacks:

- Filters: the wrapper asks a searcher without filters for more results and drops the
  ones that do not match.
- Visibility: an index can be older than the catalog, so the visibility guard checks every
  result against the current state of the catalog. It drops theses that are no longer
  public, chunks of older versions, and body chunks of a thesis whose text DSpace locked
  or put under embargo after indexing. The wrapper caches results before the guard, so the
  guard also checks a result that comes from the cache.
- Chunks: the result list carries no text of chunks. When a user asks why a thesis was
  found, the wrapper runs passage selection for that thesis, which picks its chunks
  nearest to the query. This works for searchers that return no chunks, such as DSpace,
  too.
- Trace: what each step returned and how long it took. The wrapper records it for
  maintainers and in evaluation runs.

Only maintainers may choose a setup other than the default one or ask for a trace. These
parameters sit behind a login, together with the other protection of the API
(section 7).

Filters, the cache of results, passage selection and the login are later extensions,
which the first version leaves out (chapter 1, scope of the first version).

The query safety check runs before every searcher, and a setup cannot switch it off. The
main protection against collecting problematic content is in the overview, which would
otherwise put such content together into one answer (section 4.3).

A searcher with its own index has to remove a thesis from that index too, so that
a withdrawn thesis disappears everywhere. A new model that does the whole search, such as
another search engine or a model with its own index, is one searcher class, optionally
with an index builder, registered under a name. The API, the web UI and the
evaluation tool stay unchanged.

#### Step tree

PipelineSearcher composes a search from steps, and every step gets the analyzed query. A
step takes ranked lists of candidates and returns one. A branch is the part of the tree
that feeds one input of a fusion, often a single candidate source. A candidate is a chunk
or a thesis with its score and rank in each branch, its language and the branches that
could see it. All steps take and return the same kind of list, and a candidate is a chunk
or a thesis, so a step fits wherever its unit fits. A whole other searcher can be a leaf,
and its results can then be fused with others or reranked.

| Step | Input | Output | Variants |
| --- | --- | --- | --- |
| candidate source | query | chunks or theses | dense vectors, lexical search (BM25) over lemmas, metadata chunks only, learned sparse weights with their own index, another searcher |
| fusion | several lists | one list | weighted RRF, weighted sum of normalized scores |
| aggregation | chunks | theses | best chunk, sum or mean of the n best chunks |
| passage selection | theses | theses with chunks | chunks of each thesis nearest to the query |
| reranking | list | rescored list | cross-encoder, later an LLM |
| filter | list | shorter list | faculty, year, type of thesis, language, supervisor |
| router | query and several branches | output of one branch | by type or language of the query |

Each step has its own depth, because the results depend on it. A candidate source
returns that many candidates. A reranker rescores that many from the top and keeps the
rest in their order, as in experiment 05. Weights and normalization belong to the fusion,
separately for each input. An aggregation states what it computes: the sum and the mean
of the n best chunks rank theses with fewer than n chunks differently.

The setup with the best score on known items in experiment 05, `bge-m3-meta-rerank`, as
a tree. Both sources search body chunks and metadata chunks. Leaves search, and every
inner node works on the output of its children:

```text
aggregation: best chunk
└─ reranking: bge-reranker-v2-m3, rescores the top 50
   └─ fusion: RRF, k = 60
      ├─ dense: bge-m3, depth 200, weight 1
      └─ lexical: lemmas cs and en, depth 200, weight 1
```

The same reranker can rerank the results of DSpace. It reads text, so passage selection
adds the chunks of each thesis inside the tree:

```text
reranking: bge-reranker-v2-m3, rescores the top 50
└─ passage selection: 2 nearest chunks per thesis
   └─ dspace: the search of DSpace
```

In the first version the tree has only the dense source over body chunks and the
aggregation by the best chunk. The DSpace searcher, lexical search, fusion and the reranker
are later extensions (chapter 1, scope of the first version).

#### Setups and registry

A setup is a named configuration of a searcher, for PipelineSearcher its step tree. Each
setup is one TOML file in the repository. The tree is a flat list of named steps, and
each step names the steps it reads:

```toml
name = "bge-m3-meta-rerank"
output = "theses"

[steps.dense]
type = "source.dense.v1"
index = "chunks-1000.bge-m3"
depth = 200

[steps.lexical]
type = "source.bm25.v1"
index = "chunks-1000.lemmas-cs-en"
depth = 200

[steps.fused]
type = "fuse.rrf.v1"
inputs = { dense = 1.0, lexical = 1.0 }
k = 60

[steps.reranked]
type = "rerank.cross-encoder.v1"
input = "fused"
model = "BAAI/bge-reranker-v2-m3"
rescore = 50

[steps.theses]
type = "aggregate.best.v1"
input = "reranked"
```

- An index spec lies in a file of its own: chunking, model, revision, prompt. A new setup
  costs nothing, a new index spec needs a new index build.
- `setups check` checks a setup: an unknown key or step type, a reference to a missing
  step, a cycle, a step that gets chunks where it needs theses or the other way round, an
  index without a finished build, a query encoder that does not match the index manifest.
  It prints the setup with its defaults filled in and its fingerprint. An unknown key is
  an error, so that a result never claims a setting the code did not use.
- `eval run` runs one or more setups over a version of an evaluation set, writes a TREC
  run with a results file that holds the fingerprint for each of them, and scores them
  with `eval/score.py`.
- The fingerprint is a hash of the normalized setup and the ids of its index builds, each
  with the revision of its entries. The results files of TREC runs and the caches of results
  and overviews record it.
- A setup with a reported result is never edited. A change makes a new file, as with
  versions of the evaluation set.
- Setups change only in the repository, the UI has no editor for them. The default setup
  is one line of the deployment configuration and changes with a restart of the API.
  A fallback setup without the reranker serves a node without a GPU.

The registry maps names with a version, such as `fuse.rrf.v1`, to searchers, steps and
model adapters. Index builders and language detectors have names in the registry too. Setups and index specs
refer to names, never to import paths. A new searcher, step or index builder is a new
class in a module of its own, registered under a name, so the existing code changes only
by that registration.

#### Language

Each chunk gets a language when the lexical builder indexes it, detected from its own text
by the detector that the index spec names, and the fusion reads it from that build. The
chunker detects no language
([0008](decisions/0008-language-detector-as-a-replaceable-part.md)). The lexical builder
is a later extension, and until it exists no part of the search reads the language of
a chunk. A Czech thesis
carries its English abstract in its text, and the abstract of a Slovak thesis lies in the
Czech slot of the metadata, so the language of the thesis would be wrong for many chunks.
The thesis keeps the language of its metadata for filters and display. Czech and English
are full languages in the analysis of chunks and queries, each with its own lemmatizer.
Slovak gets what is cheap: a chunk detected as Slovak gets the Slovak lemmatizer, but the
query analyzer does not choose Slovak, and the evaluation reports no separate result on
Slovak queries.

A language detector is a part of the registry of the kind `language`. A setup names the
detector of its queries in the table `[query_language]`, and the setup loader adds it to
the fingerprint. The index spec of a lexical build names the detector of its chunks and
their candidate languages. A detector returns a language with a confidence between 0 and
1, or no language. The first detector, `language.simplemma.v1`, follows the rule
`detect_language_and_share` in `explorer.texts.languages`, with the share of the words
that the language knows as the confidence.

simplemma looks up the words of the text in the dictionary of each candidate language.
A word is a run of at least three letters. simplemma reads the 100 most common distinct
words and leaves out words with a capital letter, unless at least four in five words have
one. When the two best languages know the same share, it counts again with digits,
hyphens and capital letters, and that count decides. The language whose dictionary knows
the largest share of the words wins when that share is at least one half and larger than
the share of every other candidate, otherwise the text has no language. Words that no
dictionary knows do not decide: when only Czech knows one of two counted words and no
dictionary knows the other, the text is Czech. The candidates of a chunk are the
languages that its index spec names, those of a query Czech and English.

The query analyzer picks Czech or English with a confidence, or decides that the query
has no language: a name, a code, an abbreviation or a formula. No language is
a valid result, not an error. For such a query the lexical source searches chunks in all
languages, because exact matches of names and codes help most there. The overview uses
the confidence to choose the language of its answer. Whether the language of the UI helps
as a guess for short queries is up to the evaluation.

A lexical source matches words, so it rarely finds a chunk in another language than the
query. For a query with a language, the fusion therefore treats a lexical source as blind
to chunks in other languages, and it knows for each candidate which branches could see
it. For a branch that searched and did not find a candidate, the fusion counts zero or
a score just below the last hit of that branch. A branch that could not see a candidate
counts the same way, or is left out of the score of that candidate. The plain sum of
experiment 05 favors theses in the language of the query. An average over the branches
that could see a candidate fixes that for queries in another language. It also lowers the
score of a thesis in the language of the query that only the dense source found.

The core is designed for every way of handling the lexical branch: the fusion rule above,
lexical search over metadata chunks only, leaving the correction to the reranker, no
lexical branch at all, and translation of the query as an optional step. Translation is
the only one that needs extra work, and it may wait. The evaluation decides the default,
together with the default fusion, the size of chunks and the place of the reranker.

#### Search core in the code

The package `explorer.search` holds the search core. Its modules on the critical path:

- `candidates`: rankings of chunks and of theses. A ranking sorts itself by score, breaks
  a tie by the id of the chunk or the thesis, and refuses a chunk or a thesis that comes
  twice. A chunk records its source, `body` or `metadata`. A thesis keeps the chunks
  behind it, the best first.
- `steps`: the interface `Step` and its kind `STEP` in the registry. A step names the steps
  it reads and the index specs it searches. It also says what it ranks, given what its
  inputs rank, so the loader can refuse a step that gets chunks where it needs theses.
- `dense`: `source.dense.v1` returns the chunks nearest to the query in the current build of
  an index spec, 200 by default as in experiment 05. It turns the chunks that the index
  finds into a ranking of chunks. Its key `ef_search` sets the length of the candidate list
  of HNSW separately from the depth.
- `aggregate`: `aggregate.best.v1` ranks each thesis by its best chunk.
- `pipeline`: the setup file and `PipelineSearcher`. A setup file in `config/setups/` has
  a `name` equal to the name of the file, an `output` and the tables `[steps.<name>]`, as
  in the example above. PipelineSearcher refuses an unknown key of a step, steps written as
  an array `[[steps]]`, an unknown type of a step, a step that reads a missing step or
  itself, a step outside the tree of the output, a step that cannot read the unit of its
  inputs, an output that ranks chunks, and a step named `analysis` or `visibility`, the
  stages of the platform in the trace. A setup file also has the table `[query_language]`
  with the `type` of the language detector of its queries and its keys.
- `setups`: the setup loader. It builds the language detector that `[query_language]`
  names and refuses an unknown detector or an unknown key of it. It builds the searcher,
  which looks up the current build of each of its index specs once, when the setup loads.
  A newer build reaches it when the setup loads again, under a new fingerprint. The loader
  takes the encoder of each index from the index and builds it through `EncoderCache`, so
  setups whose indexes name the same encoder with the same parameters load it once. It
  refuses an encoder that does not give the reference outputs in the manifest of the build
  (section 7.8). The fingerprint is the first 16 hexadecimal digits of SHA-256 over the
  settings of the searcher and of the detector with their defaults and the id and revision
  of each index build. The name of the setup stays out, so a renamed setup keeps its
  fingerprint. A loaded setup names the parts that the registry marks as fake, such as the
  fake encoder, so the program `explorer-api` can refuse to serve it.
- `builds`: the interfaces of the index builds that the search reads.
  `explorer.indexes.current` and `explorer.indexes.dense` implement them over PostgreSQL,
  and `explorer.testing.fake_index` in memory, so a search runs in a test without
  a database. A loaded setup keeps the build ids and revisions in its fingerprint until it
  loads again, but a run of the builder on the same build changes the entries that the
  search reads at once.
- `analysis`: the query analyzer. The language detector of the setup gives a query Czech,
  English or no language with its confidence (section "Language" above), and the analyzer
  embeds the query once for each encoder of the setup.
- `safety`: the query safety check, so far one rule: a query has 1 to 1,000 characters
  after the spaces around it are removed. The longest query of the evaluation set v1 has
  279.
- `visibility`: the visibility guard. It drops a thesis that the catalog does not know, has
  withdrawn or knows in another version, the chunks of other versions, and the body chunks
  of a locked text. A thesis that the search found only through dropped chunks goes too.
  A thesis that keeps some of its chunks keeps its score, so until its index catches up it
  can rank by a chunk that is hidden now. That takes metadata chunks in its index. The spec
  `metadata-cs-en.bge-m3` embeds them, and no setup searches them with the body chunks yet.
  `build_access_lookup` reads the access status from the catalog with a connection of the
  pool for each search. A flow test of scenario S6 over the
  synthetic corpus checks that the first full synchronization after a change hides
  a withdrawn thesis and the body chunks of a locked text, that the next runs of the chunker and the
  builder delete their entries, and that a corrected thesis shows only in its new version.
- `platform`: the platform wrapper. It takes a limit of 1 to 100 theses, as many as a TREC
  run of the evaluation keeps. It checks and analyzes the query, asks the searcher for 100
  theses more than the limit, and asks the catalog for the access status of the theses it
  found. Theses that the guard hides thus leave room for the next ones. The trace has the
  stage `analysis`, every step of the setup and the stage `visibility`.

The registry has no kind for searchers yet. PipelineSearcher is the only searcher, and
a setup file is its configuration. The kind comes with the first other searcher, such as
the DSpace searcher, together with a key in the setup file that names the searcher.

#### Search endpoints in the code

The package `explorer_api` holds the program `explorer-api`.

- `app`: `create_app` builds the FastAPI application from a function that returns the
  current platform wrapper, a function that reads the cards of theses and the configuration
  of DSpace. The platform comes from a function, so the program can load the setups again
  while the API runs. `GET /v1/search` takes the query `q`, the language of the UI `lang`
  (`cs`, `sk` or `en`) and `limit` (1 to 100, 20 by default). It returns the fingerprint
  of the setup and the theses, each with its id, version and score, the card of its
  current version from `explorer.catalog.cards` and the link to its page in DSpace from
  `thesis_page_url` of `explorer.harvest.dspace`. A thesis without a card answers 500: the visibility guard keeps
  only theses that the catalog knows, and the catalog deletes no thesis. One handler turns errors into answers:
  `InvalidRequest` gets 400, `NotFound` 404, `Unavailable` and `ConfigurationError` 503
  with a general message and an error in the log, and any other exception 500 with
  a general message, which the server logs. FastAPI answers 422 to parameters outside the
  specification.
- `logs`: every request gets an id, which the records written during it carry, the
  traceback of a 500 that the server logs included. Each request gets one line in the
  logger `explorer_api.requests` with the method, the route as it is defined (or
  `unmatched`), the status and the time. A query that the search ran goes with the name of
  the setup only to `explorer.queries`, which does not propagate its records to the root
  logger. A refused query goes to no log. `configure_logging` writes both logs to standard
  error, the log of queries with the time only to the minute.
- `start`: `open_app` gives the application over the database of a deployment. It checks
  that the database has exactly the migrations of the program, loads the default setup of
  the deployment and refuses a setup with a fake part. The link of each thesis leads to the
  DSpace in `[dspace]` of the deployment.
- `cli`: `explorer-api serve` runs the application of `open_app` in uvicorn, with
  `log_config=None` and without its access log (decision 0017). A wrong configuration,
  a missing build of an index spec, a setup with a fake part or a port that uvicorn cannot
  listen on ends it with 78, a database that does not answer with 75.
  `explorer-api openapi` writes `apps/explorer-api/openapi.json`, and a test fails when the
  file differs from the code.
- `tests/e2e_api.py` in the folder of the package is the API for the browser tests of the
  web UI. It fills a database of its own in test-db with the synthetic corpus, serves the
  setup `corpus` with the fake encoder, and drops the database when it stops on Ctrl+C or
  SIGTERM.

#### Interfaces at the points of replacement

```text
Searcher.search(query, filters, limit) -> result
Searcher.capabilities -> filters, chunks, languages, required index
QueryAnalyzer.analyze(text, ui_language) -> query: language with confidence or none,
    lemmas, embeddings
Step.run(query, inputs) -> candidates
EmbeddingProvider.embed_queries(texts), EmbeddingProvider.embed_chunks(texts)
SparseEncoder.encode(texts) -> token weights
Reranker.score(query, texts) -> scores
```

### 4.2 Indexing

The batch tools keep the catalog, the chunks and the index builds in step with DSpace.
Cron starts their regular commands on the serving node, and a maintainer starts the heavy
ones by hand. Heavy jobs run on the cluster
([0005](decisions/0005-batch-jobs-on-the-faculty-cluster.md)). Two views show the
components: one for synchronization and texts, one for embeddings, index and map builds.
Batch commands appear in both. Embeddings belong to index builds, not to synchronization:
chunks do not depend on a model, and each index spec embeds them with its own model.

![Components of synchronization and texts](diagrams/components-sync.svg)

![Components of embeddings, index and map builds](diagrams/components-index.svg)

| Component | Responsibility | Package |
| --- | --- | --- |
| Batch commands | CLI commands for synchronization, text extraction, chunking, index builds, cluster jobs and map builds. Cron starts the regular ones. Every run records its start, end, outcome and counts in the catalog, and the operator page shows them | `explorer_batch` |
| Harvester | reads pages of records from OAI-PMH in the xoai format, and the pages of theses, which show a withdrawal that OAI does not mark. It is the only part that retries requests to DSpace | `explorer` |
| Catalog | the only writer of the schema `catalog`: versions of theses, metadata, access status, supervisors, twin groups and the runs of batch commands. The texts lie in file storage. Its synchronization keeps where each harvest stands, so that a stopped run continues with the next page | `explorer` |
| Text extraction | takes the text file that DSpace makes from the PDF, or extracts the text from the public PDF where that file is missing or empty. It cleans abstracts and takes the abstract from the text where the metadata abstract is missing or cut. It drops the stored text and PDF of versions that are gone and of texts that are no longer public | `explorer` |
| Chunker | the only writer of chunks. It splits texts and metadata into the chunks of one chunking and deletes the chunks of versions that are gone and the body chunks of texts that are no longer public | `explorer` |
| Index builders | builders of dense, lexical and sparse indexes. Each adds what changed since its last build and deletes its own entries of versions that are gone and of body chunks whose text is no longer public. The lexical builder detects the language of each chunk with the detector that its index spec names and lemmatizes the chunk with the lemmatizer of that language, the same one the query analyzer uses | `explorer` |
| Cluster jobs | submit heavy jobs with their input to the cluster, fetch their results as files with manifests and import them: full index builds through their builder, map builds into artifacts | `explorer_batch` |
| Map builder | builds thesis vectors, the neighbor graph and the topic map (section 4.3), on the serving node or as a cluster job | `explorer_batch` |
| Model adapters | the same HTTP adapters as in the API, for the embeddings and sparse weights of new chunks | `explorer` |

#### Catalog and synchronization

The catalog holds every thesis record that DSpace shows publicly, as DSpace finds theses
with a locked text or with metadata only by their metadata too. Full text is used only
where DSpace publishes it.

- A harvest reads the records changed since the start of the last finished harvest, set by
  set and page by page. Synchronization saves each page in one transaction with the
  position of its set, so a stopped or killed run continues with the next page. A query
  for a single record (GetRecord) does not work on DSpace UK, so the harvester always reads
  ranges of dates.
- The position is a resumption token of OAI, which holds an offset in the list. The
  request therefore has no upper bound of time: a record that changes during the harvest
  stays in the list, and the records after it keep their offsets. When the length of the
  list that DSpace announces drops, records left it, and the harvest reads the set again.
- The date of change in OAI moves mostly with bulk saves in DSpace, and it need not move
  when access changes, for example when an embargo ends on its date. A periodic full run
  therefore reads all records again. It compares the list of ids in OAI with the catalog,
  checks the pages of the theses, because a removed thesis can stay in OAI while its page
  answers 404, and reads the fields of access (availability of files, the reason and end
  of an embargo) of every record.
- The catalog compares the content of a record and records a new version only when the
  metadata or the files differ. The fields of access do not count, a change of access
  changes the access status of the current version.
- DSpace UK keeps HTML entities in metadata values, such as `&quot;` for `"`. On
  2026-12-14, 4,957 theses had them, mostly in titles, abstracts and keywords, and 72
  values were escaped twice. The synchronization stores every value with characters
  instead, unescaped until it stops changing, and computes the content hash from these
  values. A name counts as an entity only with its semicolon, because `html.unescape`
  alone turned "sport&regeneration" in an abstract into "sport®eneration". DSpace UK
  splits keywords at semicolons, also at the one that ends an entity, so `&amp`, `&apos`,
  `&gt`, `&lt` and `&quot` at the end of a value are unescaped too. A version stored
  before the synchronization unescaped the values still holds the entities, so each run
  first rewrites such versions in place with the new hash, and the harvest then finds
  their content unchanged.

DSpace UK does not version its records. An erratum is one more file next to the text, and
the text itself stays. A version in the catalog is therefore the state of the metadata
and files of a record as the harvester saw it. Chunks and index entries belong to one
version, and the visibility guard compares them with the current one (section 4.1).

When DSpace locks the text of a thesis, the catalog marks it as not public and the
visibility guard hides its body chunks at once.

The access status of a thesis is one of three:

- Public: `uk.file-availability` is V, or P when only some annexes are locked, and
  neither the record nor the text file of the body has a restricted `drm`.
- Text locked: any other availability or `drm`. The metadata stays public. A value of
  availability that the catalog does not know locks the text too.
- Withdrawn: OAI sent a deleted record, a full harvest no longer lists the thesis, or its
  page answers 404, 410, 401 or 403 or leads to the login page. A collection from which
  a full harvest lists no thesis at all withdraws nothing, because a broken set or
  a renamed collection is more likely than a collection whose theses all left. Another
  error of one page, a redirect to another host and more than five redirects leave the
  thesis as it is.

`explorer.catalog.access` gives the visibility guard the current version and the access
status of each thesis.

`explorer.catalog.cards` defines the card of a thesis, the fields that a result shows: title
with its language, authors, year, faculty, type of thesis and defence status.
Synchronization stores the card of a record with every version, and `find_cards` reads it
from the current version of each thesis. `build_card_lookup` does the same for the API with
a connection of the pool for each search.

The scope of processing is a list of ids of theses, named by `scope` in the deployment
configuration. The catalog holds every thesis. Text extraction, the chunker and the index
builders work only on the theses in scope, and the full harvest checks only their pages.
`dev.toml` names the corpus of the evaluation set v1, 5,029 theses. `full.toml` names no
scope, so every thesis is in scope.

Hiding has to be quick, deletion does not. The visibility guard hides a withdrawn thesis,
the old version of a corrected one and the body chunks of a locked one from the first
synchronization run that sees the change, at the latest from the periodic full run. The
stored text and PDF, the chunks and the index entries of what it hides leave in the next
runs of text extraction, the chunker and the builders, with no deadline of their own.
Backups are not cleaned of them.

The catalog also records:

- Defence status: the field `uk.thesis.defenceStatus`, and where it is missing, the grade
  (a failed grade gives N, a recognized one U, any other grade O, no grade no status).
  Unsuccessful theses stay findable, and every attempt at a defence is a record of its
  own, as in DSpace.
- Supervisors: the name as DSpace writes it, "Surname, Name". Variants that differ only in
  a trailing comma or spaces are joined, variants that differ in diacritics only after
  a check. DSpace has no ids of persons, so namesakes stay one name.
- Twin groups: a recognized rigorous thesis with its original thesis, or several records
  of one thesis defended more than once. Search shows every record of a group, as DSpace
  does. The map, the neighbor graph and the evaluation take one record of each group: the
  last one with status O, which for a recognized rigorous thesis is its original thesis.
- Errata, shown as one more file of the thesis.
- Runs: every run of a batch command with its start, end, outcome and counts. A run of
  synchronization is a SyncRun, and the state of the catalog after a finished harvest is
  a snapshot. A run holds a lock of its command in PostgreSQL, so a second run of the same
  command exits with 75. PostgreSQL drops the lock when the process dies, and the next run
  closes such a run as interrupted.

The first version takes the defence status only from the field `uk.thesis.defenceStatus`
and records no supervisors, twin groups or errata. These are later extensions (chapter 1,
scope of the first version).

#### Texts and chunks

- The text of a thesis is by default the text file that DSpace makes from the PDF. It
  matches the text of the PDF and is about 40 times smaller. The body of a thesis is the
  file described as "Text práce". A locked file answers with a redirect to an HTML page
  instead of an error, so extraction checks what it got.
- Where the text file is missing or empty and the PDF is public, the extractor reads the
  PDF itself. PDFs are downloaded only for these theses and kept in file storage. Scans
  without a text layer would need OCR, a later extractor behind the same interface.
- Abstracts from the metadata come without HTML entities from the catalog and are cleaned
  of headers copied from the PDF. Half of them are cut at about 1,320 characters and some
  theses have none, so the extractor takes the abstract from the text where the metadata
  abstract is missing or cut.
- A chunking says how the texts or the metadata of versions become chunks. The core
  starts with chunks of up to 1,000 characters, as in the experiments, and the evaluation
  decides the final size. Each chunk records its thesis, version, position and source
  (body or metadata). Its language comes from the lexical builder (section 4.1).
- Metadata chunks hold the title, the keywords and the abstract, one language each.
  Theses without public text get only metadata chunks, and only with them does search find
  such theses, about 580 of evaluation set v1.
- Each chunking has its own schema `chunks_<chunking>`, shared by all index builds over it.
  The chunker deletes the chunks of withdrawn and older versions, and the body chunks of
  texts that are no longer public. Until each build over the chunking has caught up, the
  visibility guard hides its entries of those chunks.

The first version reads only the text files of DSpace. Own extraction from PDF and the
cleaning of abstracts are later extensions (chapter 1, scope of the first version).

The stored texts are the record of text extraction. The file storage holds one compressed
file for each text that the catalog lists, named by the id and the version of the thesis.
`explorer-batch extract` downloads the missing texts, checks their size and MD5 against the
catalog and deletes the texts that the catalog no longer lists. DSpace UK sends the address
of a file in OAI on to its form with `/handle/`, so `extract` asks for that form directly
and asks the address in OAI only when the form answers 404. A locked file ends on the HTML
page of the login.

A chunking is a file in `config/chunkings/` with its name, its source (`body`, the
default, or `metadata`) and, for the body, its limit of characters. The chunker makes the
schema of a chunking with the tables `versions` and `chunks` and keeps the settings of the
chunking there, so a changed chunking needs a new name. The first chunking, `sentences_1000`, splits texts as the setup bge-m3-semantic of
experiment 05: at whitespace after a full stop, an exclamation mark or a question mark,
with sentences joined up to 1,000 characters and a longer sentence cut at the limit. The
chunker writes no language, because decision
[0008](decisions/0008-language-detector-as-a-replaceable-part.md) leaves the language of
a chunk to the lexical builder. A schema that the chunker made while it still wrote one
loses its column `language` and the key `languages` of its stored settings on the next run
of the chunker, and its chunks stay as they are.

The chunking `metadata_cs_en` makes the metadata chunks of the setups bge-m3-meta-* of
experiment 05. `explorer.texts.metadata` builds a Czech and an English chunk of each
version. The first `dc.title` and the first `dc.title.translated` go to the English chunk
when their language is English, otherwise to the Czech one. The keywords are the values of
`dc.subject` in the language of the chunk, split at `|`. The abstract is `uk.abstract.cs`
or `uk.abstract.en`, otherwise `dc.description.abstract` in the language. A chunk joins
its titles, keywords and abstract with line feeds, is never split, and an empty chunk is
left out. Over the 5,029 theses of evaluation set v1, 5,018 get the chunks of experiment
05, and the other 11 have another abstract or translated title in the catalog than in its
corpus file. `explorer-batch chunk` takes the metadata from the catalog and needs no
`extract`. `explorer.catalog.texts.list_metadata_versions` names the current version of
every thesis in scope that is not withdrawn, a thesis with a locked text included. The
chunks of a version never change, because changed metadata make a new version. The one
exception is a version that the synchronization rewrote without HTML entities: the
chunker does not see the change, so metadata chunks made from it before keep the
entities until their schema is made again, and so do the index builds over these chunks.

#### Index builds

An index spec says what an index is built from: a chunking and an encoder (model,
revision, prompt, dimension) or an analyzer. It names its builder by its name in the
registry. An index build is one built instance in its
own schema `index_<build>`, with a manifest: the spec, the model and its revision, the
revision of the entries, the snapshot of the catalog, counts, and where and when it was
built.

An index spec is a file in `config/index-specs/`, such as `chunks-1000.bge-m3.toml`, with
its name, its builder and the parameters of the builder. The table `indexes.builds` lists
the builds of every spec, and `explorer.indexes.builds` reads and writes it. The row of
a build holds its manifest: the spec that the build started with, whose encoder pins the
model and its revision by its registered name, and from the last finished run the
revision of the entries, the snapshot, the numbers of chunks and theses, the computer and
the time. The revision is 1 after the first finished run and grows by one with each
finished run that changed the entries. A run changes the entries before it saves the next
revision, so the same revision of a build means the same entries only while no run of the
builder works on it. The manifest of a dense build also keeps the reference outputs of its
encoder (section 7.8), and where its vectors were computed when a run took them from
elsewhere than a model in its own program. A spec whose builder or parameters change needs
a new name. The current build of a spec is its newest build with a finished run, so a new
build replaces the old one only after its first run.

A spec names one chunking, so the metadata chunks of `metadata_cs_en` have a spec of their
own, `metadata-cs-en.bge-m3`, with the builder and the encoder of `chunks-1000.bge-m3`.
The deployment of the whole university lists both specs, so that the cluster computes the
vectors of the metadata chunks before a setup needs them (decision 0005 counts these chunks
among the passages). Without `--vectors`, its `index build` would embed them on the CPU of
the computer of the maintainer. That computer embedded 1.4 metadata chunks a second (496
chunks of evaluation set v1), about 67 hours for the whole university. Their vectors
therefore come from the cluster with `--vectors` first.
`dev.toml` lists only the spec of the body chunks: no setup searches the metadata chunks
yet, and with two dense specs its `embed export` would need `--spec`.

Every builder keeps the same contract:

- It asks the catalog what changed since its last build: new and changed versions to add,
  older and withdrawn versions to remove, and versions whose text is no longer public, of
  which it keeps only the metadata chunks. It deletes its own entries of whatever it
  removes, so that their text does not stay in the index.
- It can run again without harm, and after a crash or a preempted job it continues where
  it stopped.
- Cached embeddings are keyed by a hash of the text, the chunking and the encoder (model,
  revision, prompt, dimension). A changed text, chunking or encoder never reuses old
  vectors.
- The manifest records the revision of the entries. The setup loader in the API reads
  the manifests again every few minutes, so an update of a build changes the fingerprint
  of every setup that uses it without a restart, and a cached result never outlives the
  index it came from.

The cache of embeddings by the hash of a text and reading the manifests again while the
API runs are later extensions, which the first version leaves out (chapter 1, scope of the
first version).

`explorer-batch index build` runs the builder of each index spec that the deployment
configuration names in `index_specs`, all in one run of a batch command. In the code,
`IndexBuilder` in `explorer.indexes.builders` names its encoder and has the methods
`find_changes` and `build`, and the registry knows builders by the kind `INDEX_BUILDER`.
The caller creates the encoder before the run and passes it to `build`, so `index build`
can also pass an encoder that reads the vectors that a job on the cluster computed. A
builder reads the changes from the chunks of its chunking, which the chunker keeps in step
with the catalog in its own runs. The manifest records the newest snapshot of the catalog when the
run started, and the chunks can lag behind it, so the fingerprint of a setup records the
revision and not the snapshot. The first builder, `index.dense.v1`, keeps one vector per
chunk as `halfvec` under an HNSW index for cosine distance. It writes chunks in batches,
each in one transaction, and the size of the next batch follows the time of the last one,
so that a batch takes about five seconds. A stopped run leaves the versions it has not
finished to the next run, and a version that the chunker split again since the last run
is removed and added again. Every run checks the encoder against the reference outputs
that it gave when the build started, so one build never mixes the vectors of two encoders
that `check_reference_outputs` tells apart.

A new dense build writes its entries without the HNSW index and creates the index after the
last entry, as a unit of work of its own before the manifest. Inserting into the graph row
by row kept a run with the vectors of the cluster at 240 to 280 chunks a second on the
notebook that the maintainer used until 2026-12-13, with the database busy in the inserts.
On the computer of the maintainer, the 963,758 chunks of v1 copied into a new table went
in at 3,253 a second without the graph
and at 236 a second into it. Creating the index over all of them then took 188 s with
`maintenance_work_mem` of 3 GB and four workers, and 220 s in a run over 20,000 fewer
chunks. With the vectors of the cluster and without the graph, the program needs more time
than the inserts: it turns 2,030 vectors of v1 a second into the text that pgvector reads,
21,719 characters each. A stopped run leaves the index to the next run, and a build without
it has no manifest yet, so search does not use it. A build that has the index already, such
as one that a run after `sync` extends, inserts into it. The memory and the parallel
workers that PostgreSQL gives the index come from `index_build_memory_mb` and
`index_build_workers` in the table `[database]` of the deployment, because they depend on
the machine of the database. A parallel build keeps the graph in shared memory, and Docker
gives a container 64 MB of it unless `shm_size` in `compose.yaml` says more.

Search reads a build through `CurrentBuilds` in `explorer.indexes.current`, which finds the
current build of a spec, and `DenseIndex` in `explorer.indexes.dense`, which returns the
chunks whose vectors have the highest cosine with the vector of a query. HNSW searches with
a list as long as the request, up to 1000, and with an iterative scan above that, so it
returns as many chunks as the query asks for and not only the 40 that its list holds by
default. A step `source.dense.v1` with the key `ef_search` sets the length of the list
itself, from 1 to 1000. A `DenseIndex` from `CurrentBuilds` with `exact` compares the query
with every entry instead and decides equal scores by the chunk id, so that a stored run
gives the same ranking again.

Where builds run:

- New theses go into the existing builds on the serving node. The builders embed their
  chunks through the model server.
- A full build runs as a cluster job. The job processes the corpus in shards and keeps
  its state per shard, so that a requeued job does not start again. It writes vectors with
  a manifest as files. The batch tools fetch them into file storage and import them, and
  the database on the serving node builds the vector index. A data directory is never
  copied. A cluster job runs the full build of any builder, and the builder imports its
  own result, so a new kind of index, such as sparse weights, needs no change of the
  cluster jobs.
- A map build runs on the serving node when it fits there, otherwise as a cluster job
  whose results the batch tools import into `artifacts`.

The job scripts for SLURM lie in `apps/explorer-batch/slurm/`, and
[cluster.md](cluster.md) describes the environment that they run in on the MFF cluster.
The subpackage `explorer.cluster_jobs` reads and writes the files of the jobs. Each run of
a job has a folder whose `in/` holds the shards of texts to embed and their manifest.
`explorer-batch embed export` writes them from the chunks of one chunking. A job with
`explorer-batch embed run` writes the vectors of each shard into `out/`, with the job and
the node that embedded them and the models of its GPUs. The manifest of an export carries
its index spec, and an encoder that gives each text its vector from `out/`, by the kind
and the hash of the text, lets the builder of that spec build from them.

`explorer-batch index build --vectors <run folder>` builds from them with that encoder.
The spec of the export is one that the deployment lists in `index_specs`, so the vectors
of the cluster fill the same build that the model of the deployment keeps in step with
new theses. The model also embeds the chunks that the export does not hold. On evaluation
set v1, search over a build from vectors of the cluster and search over the build from the
notebook that the maintainer used then passed the regression against each other
(decision 0005).

#### Open

- How often synchronization, chunking and index updates run, and how often the map and
  the neighbor graph are rebuilt. It depends on what each step costs, so the intervals
  come after the first measurements.
- Storage at full scale: PostgreSQL with pgvector stays until a scaling test on the
  cluster shows whether it is enough, and whether the vector index needs quantization or
  a smaller form (0005).
- Whether thesis texts may stay in the storage of the cluster during jobs, and a directory
  there for large data. This waits for the administrators of the cluster.
- Whether DSpace derives the defence status from the grade in the same way. The rule above
  follows what the records show.

The administrators of the cluster answered the question on thesis texts on 2026-11-29:
passages of theses and their vectors may lie in `/work`. The project keeps them in
`/work/<login>/explorer/`, readable only by its user ([cluster.md](cluster.md)).

#### Interfaces at the points of replacement

```text
Extractor.extract(version, files) -> text, or none with a reason
Chunker.chunk(text, chunking) -> chunks with position
LanguageDetector.detect(text, languages) -> language with confidence or none
Lemmatizer.lemmas(text, language) -> lemmas
IndexBuilder.find_changes(build) -> versions to add and versions to remove, newest snapshot
IndexBuilder.build(build, changes) -> updated index build and its manifest
```

### 4.3 Topic map and overview

This section stays at a high level. The map builder in the batch tools builds the topic
map (section 4.2), and the API only reads it. The overview and the explanations run in
the API on top of the search.

![Components of the overview, explanations and map in the API](diagrams/components-overview.svg)

The platform wrapper, the visibility guard and the model adapters are the components of
section 4.1, and the view of that section shows their other relations.

| Component | Responsibility | Package |
| --- | --- | --- |
| Overview and map endpoints | REST endpoints for the overview, the explanation of a neighbor edge, the topic map of one version and the neighbors of a thesis | `explorer_api` |
| Overview | answers a question from the theses the search found: selects chunks, lets an LLM write an answer with citations and keeps only the claims the verifier confirms | `explorer` |
| Gates | small checks that let an overview through or stop it with a reason. The safety gate cannot be switched off, the configuration of the overview names the others | `explorer` |
| Explanations | explain what two neighboring theses share, from the stored chunk pairs of their edge. An explanation is generated on the first request and then cached | `explorer` |
| Map reader | reads one version of the topic map and the neighbors of a thesis from `artifacts` | `explorer` |
| LLM adapters | HTTP adapters of LLMProvider and Verifier, which call e-INFRA or a self-hosted LLM | `explorer` |

#### Topic map

- There is one precomputed map of the whole university. Maps of single queries may come
  later, or never.
- The map shows only theses with full text, and one record of each twin group. Theses
  without public text are found by search, as in DSpace, but are not in the map.
- The map builder works as a chain of artifacts for one snapshot: thesis vectors, the
  neighbor graph (the k nearest theses of each thesis, computed exactly), 2D coordinates,
  layers of clusters, their labels, and the volume of topics by year. Each map step stores
  its output as an artifact with an id of its own and the parameters it ran with. A map
  version is the choice of one artifact of each step, so projection, clustering and labels
  can be replaced and compared. The deployment configuration names the map version the UI
  shows, as it names the default setup.
- Thesis vectors come from a thesis representation with a configuration of its own, built
  from the chunk vectors of an index build. A change of the search setup therefore does
  not move the map. Whether a thesis vector is the mean of its chunk vectors or the vector
  of its abstract, experiments decide.
- An LLM labels the clusters from sample theses and key phrases, from the smallest
  clusters up, one call per cluster, during the map build.
- A new snapshot gets a new map, and its layout may change. Stability between versions
  does not matter for now.
- For each edge of the neighbor graph the map builder stores the few most similar pairs of
  chunks of the two theses. The chunk vectors exist already, so this is cheap.
- The API sends the map of one version as one response (chapter 3), and the web UI draws
  it. A map version never changes, but a thesis withdrawn after its snapshot must not
  show. Next to the map, the API therefore sends as a small response of its own the list
  of theses withdrawn or locked since that snapshot. Browsers keep this list only briefly,
  and the web UI hides those theses. The neighbors of a thesis go through the visibility
  guard.
- The map and the search meet only through thesis ids: the results of a search are
  highlighted in the map, and the detail of a thesis opens its neighborhood. A record
  outside the map that belongs to a twin group shows the neighbors of the record that
  represents the group. Theses without public text have no neighbors, and the volume of
  topics by year starts in 2006, because older theses have no public text.

#### Explanations of neighbor edges

An explanation is generated on the first request, only from the stored chunk pairs of the
edge. The visibility guard checks both theses first, so a thesis that was withdrawn or
locked after the map build never reaches the LLM. The verifier checks the claims against
the chunks. The cache key is the pair of theses, the snapshot and the fingerprint of the
configuration of explanations (thesis representation, generator, verifier, prompt). The
cache entry records the versions of both theses, and the API drops it when one of them
changes, is withdrawn or loses its public text (chapter 3).

#### Overview

- The overview gets the same query, filters and setup as the search and works with the
  same candidates. It takes the result of the search from the short cache of the platform
  wrapper, or computes it again, because the search is deterministic.
- The overview cites only theses with public text. A thesis without public text stays in
  the results, but gives the overview no chunks.
- It is a request of its own, so the search returns its results without waiting for it.
  The overview comes as a whole, and a deployment can switch it off.
- The overview selects chunks with a limit per thesis and in total, chooses the citations
  first, and then the LLM writes the answer with the numbers of the cited chunks. The
  verifier checks each claim against its chunk, and claims without support drop out.
- Gates stop the overview with a reason. The first gate runs before generation and stops
  it when the chunks are too few or too weak. RRF gives the first candidate the same score
  for a strong and a weak match, so the overview scores its chunks with the reranker even
  when the search setup has none. The second gate runs after verification and stops an
  answer with too few supported claims. The safety gate keeps the overview from
  summarizing problematic places in theses, such as personal data. It checks the chunks
  before generation, so that such content never reaches the LLM, and the answer after
  verification. It cannot be switched off, as the query safety check cannot, and the
  configuration names the other gates. Each gate gets the query and the chunks or the
  verified answer and returns pass, or stop with a reason, so a new gate needs no change
  elsewhere.
- The answer is in the language of the UI, unless the query analyzer is confident that the
  query is in another language.
- The cache key is the normalized query, the filters, the language of the answer, the
  fingerprint of the setup and the fingerprint of the configuration of the overview
  (generator, verifier, prompt templates, gates and their thresholds, chunk limits, the
  reranker it uses). There is no cache by similarity of queries, because two similar
  queries can need different answers.
- The generator, the verifier, the prompt templates and the whole overview method can be
  replaced. The verifier is an LLM for now. A small NLI model, served by the model server
  like the other models, could take its place behind the same interface.

#### Open

- The thresholds of the gates come with the implementation.
- What the safety gate refuses waits for the supervisor.
- Pages and colors for supervisors (UC9) can stand on the catalog and the clusters of the
  map, once the names of supervisors are joined (section 4.2). Their scope in the UI is
  open.
- Which library draws the map in the browser, for example Embedding Atlas or datamapplot.

#### Interfaces at the points of replacement

```text
MapStep.run(inputs, parameters) -> artifact with its id
Explainer.explain(edge) -> verified explanation
OverviewMethod.answer(query, filters, setup, ui_language) -> verified answer with
    citations, or a stop with a reason
Gate.check(query, chunks or answer) -> pass, or stop with a reason
LLMProvider.generate(prompt) -> text
Verifier.verify(claim, chunk) -> supported or not
```

## 5. Runtime views

Each view numbers the requests in their order. Answers go back the same way and are not
drawn.

### 5.1 A query with the default setup

![Runtime of a query with the default setup](diagrams/runtime-query.svg)

- The query analyzer runs once per query (steps 5 to 7) and computes only the embeddings
  that the steps of the setup need.
- The candidate sources run in parallel (step 9). Sources that support filters get them,
  filter steps of the tree apply the rest, and the wrapper only adds the filters that
  a searcher lacks as a whole (section 4.1).
- The wrapper caches the result before the visibility guard (step 14). The guard then
  checks every result, also one from the cache (steps 15 and 16), because an index build
  and a cached result can be older than the catalog.
- The result carries no text of chunks. When a user asks why a thesis was found, a second
  request lets the wrapper run passage selection for that thesis.
- With the fallback setup without the reranker, steps 12 and 13 drop out.

### 5.2 A new thesis from DSpace to a search result

![Runtime of a new thesis from DSpace to a search result](diagrams/runtime-new-thesis.svg)

- Cron starts steps 1 to 4 on the serving node: synchronization, text extraction, chunking
  and the update of the index builds. A thesis that needs its own text extraction also
  gets its PDF downloaded.
- A full build, for example for a new index spec, runs as a cluster job instead of steps 3
  and 4, and the batch tools import its result (section 4.2).
- The setup loader reads the manifests again every few minutes (step 5). The fingerprints
  of the setups then change without a restart, and cached results of the old revision no
  longer match.
- The thesis reaches the topic map only with the next map build.

### 5.3 A thesis withdrawn or corrected in DSpace

![Runtime of a thesis withdrawn from DSpace](diagrams/runtime-withdrawn.svg)

- OAI does not mark withdrawn records. The periodic full run finds them by the list of ids
  and by pages that answer 404 (step 1).
- Step 6 stands for three things in the API. The visibility guard drops the thesis from
  every result, cached ones included, the API drops cached overviews and explanations that
  cite it, and the map comes with the thesis on its list of hidden theses.
- Text extraction drops the stored text and PDF of the thesis, the chunker its chunks and
  each builder its entries, in their next runs (step 7). This has no deadline, because the
  guard already hides the thesis (section 4.2).
- A corrected thesis, whose metadata or files changed, gets a new version. The visibility
  guard hides the entries of the old version at once, and the next runs replace them with
  the chunks and entries of the new version.
- A text that DSpace locks works like a withdrawal for the body chunks: the guard hides
  them at once, and the next runs delete them.

### 5.4 An evaluation run

![Runtime of an evaluation run](diagrams/runtime-evaluation.svg)

- `eval run` loads the setup by its name through the same setup loader and platform
  wrapper as the API (section 4.1), so it measures the code that serves users.
- The run searches only the corpus of the evaluation set. Each version of the set has its
  own index builds over its corpus, so a run ranks only those theses and repeats with the
  same builds.
- It writes a TREC run and, next to it, a results file with the fingerprint of the setup
  and the trace of each step. `eval/score.py` reads the run named in the results file and
  writes the metrics into that file. Among them is judged@10, the share of the top 10 that
  has a judgment.
- A run judges nothing. The pooled theses are graded with an LLM while a version of the
  evaluation set is prepared, before it is frozen. A run calls an LLM only when its setup
  uses one, for example as a reranker.
- Setups that share steps with the same configuration and inputs run them only once.
- At full scale the run is a cluster job
  ([0005](decisions/0005-batch-jobs-on-the-faculty-cluster.md)). A cluster job cannot
  reach the database of the serving node, so it starts its own PostgreSQL and loads the
  index builds of the set from files (section 6.1). How long that takes, the scaling test
  shows.

In the code, `explorer_eval.runs` searches each query of `eval/<version>/queries.jsonl`
through the platform wrapper and keeps at most 100 theses per query. It writes the TREC run
to `data/runs/explorer-eval/<version>/<setup>.run` and the results file to
`results/<version>/<setup>.json`, which git keeps. The results file holds the settings of
the setup, its index builds, the fingerprint, the median and the 95th percentile of the
query times, the median time of each stage of the trace, and the queries that the query
safety check refused. Until the last query, each answered query is a line of a progress
file, so a stopped run continues with the next query. A run that cannot read the progress
file, or finds one of another fingerprint or of other queries, starts again, so a run never
mixes two index builds. The command `explorer-eval run --setup <setup> --eval-version
<version>` gets the platform wrapper from a function that its program gives it. SIGTERM and
Ctrl+C set the stop flag of `explorer.stopping`: the run finishes the query in progress, and
when queries remain, the command exits with 75 and continues when it runs again.

The program `explorer-eval` runs from the root of the repository. `explorer_eval.platforms`
loads the deployment of `--config` or `EXPLORER_CONFIG` and opens the setup of
`config/setups/` over the current index builds in its database, with the visibility guard
over its catalog. A configuration error ends the program with 78 and a database that does
not answer with 75.

The command `explorer-eval compare` compares the runs of two results files that
`eval/score.py` scored for one version. It passes when the means of MRR@10 and of nDCG@10
differ by at most 0.01, the 90% intervals of the mean difference of MRR@10 over the
known-item queries and of nDCG@10 over the judged topics lie within ±0.01, and the mean
rank-biased overlap of the two rankings of a query is at least 0.9. `eval/compare_runs.py`
gives the differences per query. `explorer_eval.comparison` draws 10,000 samples of them
with replacement, from a fixed seed, and takes the 5th and the 95th percentile of the
sample means (decision
[0029](decisions/0029-equivalence-test-in-the-regression-of-setups.md)). It exits with
1 when a criterion fails. Two builds of one index spec are interchangeable when their runs
pass, and these are also the criteria of the regression of a setup against experiment 05.

`explorer-eval setups regression --setup <setup> --eval-version <version> --baseline
<results file>` runs a setup, lets `eval/score.py` score the run, compares it with the
baseline and writes the verdict `config/setups/<setup>.verdict.json`, a failed one too.
The verdict records the criteria and a fingerprint of the setup file, the files of its index
specs and the encoder of each index build that the setup searched. An encoder counts by its
name with its parameters and by 16 hexadecimal digits of SHA-256 over the reference outputs
in the manifest of the build. The registered name of the encoder pins the model and its
revision. The digest also changes when another library or device gives the reference texts
other vectors, which the name does not show, so a build whose vectors another GPU computed,
such as one from the cluster, gets a digest of its own. The verdict also records both
bounds of each interval. `explorer-eval setups check` computes the fingerprint again
without a database, from the files and the encoders in the verdict. It fails when a setup
of `config/setups/` has no verdict, and when a verdict failed, names another setup than its
file, holds other criteria than the current ones or no longer matches. It cannot see a new
build with another model while the files stay the same. The job `quality` of CI runs it
after `tools/check.py`.

`explorer_eval.golden` keeps the golden runs of
[0021](decisions/0021-models-live-services-and-regression-in-ci.md) in
`apps/explorer-eval/golden/`: the
TREC run of every setup of `config/setups/` over eight synthetic queries, and the versioned
names of its steps. A golden run searches the dense build of the synthetic corpus of
`explorer.testing.corpus` in PostgreSQL exactly, without HNSW, and that build stands in for
every index spec of the setup, with the fake encoder in place of the model. A test in CI
builds each golden run again and fails when the order of theses differs, a score moves by
more than 0.0001 or the names of the steps changed. Another test fails when a step of the
registry is in no golden run. `explorer-eval golden refresh` builds the runs in a new
database of test-db, stores them and deletes the runs of setups that no longer exist. It
keeps the stored run of a setup whose order changed while its steps kept their names, so
a change of a ranking needs a new version of the step that causes it.

### 5.5 An overview

![Runtime of an overview](diagrams/runtime-overview.svg)

- The cache key needs the language of the answer, which comes from the query analysis, so
  the overview first gets the result of the search (step 3). A cached overview with the
  same key then ends the request at step 4.
- Step 3 takes the result of the search from the short cache of the platform wrapper. When
  the entry has expired, the wrapper runs the search again.
- The first gate needs a score that says how well a chunk fits the query, so the reranker
  scores the chunks even when the setup has none (steps 5 to 7).
- The safety gate checks the chunks before they reach the LLM (step 7) and the answer after
  verification (step 12).
- Any gate can stop the overview. The API then returns the reason instead of an overview,
  and the results of the search stay as they are.

### 5.6 An explanation of a neighbor edge

![Runtime of an explanation of a neighbor edge](diagrams/runtime-explanation.svg)

- A cached explanation ends the request at step 3.
- The visibility guard checks both theses (step 4), so a thesis withdrawn or locked after
  the map build never reaches the LLM.
- The LLM sees only the stored chunk pairs of the edge, and the verifier checks the claims
  against them (steps 5 to 7).

## 6. Deployment

No serving node is fixed. The prototype does not have to run in operation, but it has to
be ready to run (chapter 1). Three things show it: the deployment views below with the
hardware the whole university needs, Docker Compose that starts the system, and one run
of the whole pipeline over the whole university as jobs on the faculty cluster or on
MetaCentrum. Whatever can be measured is measured on the hardware that is available, the
computer of the maintainer and the nodes of the cluster, and each measurement names its
hardware. A measurement on the notebook comes from the computer that the maintainer used
until 2026-12-13, which had an NVIDIA GPU.

### 6.1 Environments

![Deployment of the prototype](diagrams/deployment-prototype.svg)

![Deployment for development](diagrams/deployment-development.svg)

| Environment | What runs there | How | Data |
| --- | --- | --- | --- |
| computer of the maintainer, without an NVIDIA GPU | the programs for development and tests, and evaluation on the corpus of an evaluation set. The vectors of chunks come from the cluster, and the models inside the programs embed queries on the CPU | Docker Compose | the catalog with the corpus of an evaluation set and its index builds (`dev.toml`), and the whole university (`full.toml`, section 6.2) |
| serving node | the reverse proxy with the files of the web UI, the API, the model server, the database, file storage, the batch tools started by cron | Docker Compose ([0002](decisions/0002-containerization.md)) | the catalog, chunks, index builds, artifacts and caches |
| MFF HPC cluster, or MetaCentrum | heavy jobs: bulk embeddings, map builds, evaluation runs at full scale, scaling tests. A job brings its own model server, and for scaling tests and full evaluations its own PostgreSQL | SLURM (PBS on MetaCentrum), the same images under Podman or Apptainer ([0005](decisions/0005-batch-jobs-on-the-faculty-cluster.md)) | chunks, vectors or index builds as files on the way in. Vectors, sparse weights, map builds and evaluation results as files on the way out |

- The cluster runs no service. Its jobs have time limits from 12 hours to 7 days and can
  be preempted, so every job continues where it stopped.
- A job cannot reach the database of the serving node. The batch tools there submit jobs
  over SSH and import their results (section 4.2). Evaluation jobs come from the computer
  of the maintainer. The two groups of the prototype view keep the instances on the
  cluster apart from the serving node for this reason.
- A PostgreSQL inside a job loads the index builds it needs from files, and only results
  leave the job. A data directory is never copied.
- The MFF cluster is one SLURM cluster, `chimera`, and its jobs run from a uv environment
  in `/work`, installed from `uv.lock`, instead of the images (decision 0005). A GPU job
  takes an L40S in `gpu-ffa` for up to 12 hours or in `gpu-ffa-long` for up to 7 days,
  where no other job preempts it. Installation runs in `ffa-short`, because some of its
  nodes reach the internet and the GPU nodes may not ([cluster.md](cluster.md)).
- Docker Compose serves development and evaluation on the computer of the maintainer, and
  the prototype.
  Manifests for another target, such as Kubernetes, come only when the target is known.

### 6.2 Deployment configuration

The deployment configuration names what a deployment serves: the setup in `default_setup`,
which is the default setup or the fallback setup without the reranker, the map version the
web UI shows, whether the overview runs, and where the models run (in process, our own
model server, TEI or vLLM)
with the revisions their adapters serve. It also names the database without its password
and the level of logs. The programs read it when they start, so a change takes effect with
their restart. The files lie in `config/deployment/`, one for each deployment, and the
password comes from the environment variable `EXPLORER_DATABASE_PASSWORD`. The LLM comes with the configuration of the
overview, of explanations and of the map build (chapter 8).

The computer of the maintainer has two deployments. The one of `dev.toml` keeps the catalog
of every thesis, and texts, chunks and index builds only for the corpus of the evaluation
set v1. The one of `full.toml` keeps them for the whole university, in a database of its
own on the same server, with its file storage on another disk.

### 6.3 Hardware for the whole university

Counts come from the full harvest of experiment 04, the times from experiment 05 on the
notebook, the model sizes from decision 0004, and the sizes of indexes are estimates from
published figures. The vector index of v1 was built on the computer of the maintainer. The
evaluation and the scaling test on the cluster decide the real needs.

| Item | Value |
| --- | --- |
| theses with a usable text | 157,252, with 27.6 billion characters |
| chunks of up to 1,000, 2,000 or 4,000 characters | about 30.4, 14.6 or 7.1 million |
| texts | about 30 GB |
| vectors of BGE-M3 (1,024 dimensions) | 60 to 130 GB by precision, about 63 GB in half precision for 30 million chunks |
| HNSW index over vectors in half precision | 72 to 82 GB for 31 million chunks, 18 to 21 GB for 8 million |
| HNSW index over binary vectors, with rescoring by the full vectors | 12 to 23 GB for 31 million chunks. On 100 million vectors AWS reports a recall of 0.93 instead of 0.965 |
| building the vector index | several hours and about 80 GB of maintenance memory for PostgreSQL. Over the 963,758 chunks of v1 it took 188 s and 220 s in two runs, with `maintenance_work_mem` of 3 GB and four workers |
| models | BGE-M3 and the reranker about 2.3 GB each in full precision, about half in float16 |
| reranker | 0.9 s per query on the GPU of the notebook against 0.1 s without it, measured on the 5,029 theses of v1 with exact search. Not measured on a CPU or at full scale |
| two-level retrieval: first the theses by one vector each, then the chunks of the best of them | an index of about 160,000 thesis vectors, about 0.3 GB, and the vectors of about 38,000 chunks, about 78 MB, read per query. The loss of quality is not measured |

What follows from the estimates:

- An index of all chunks of up to 1,000 characters needs tens of GB of memory for the
  vector index on the serving node, and about 80 GB while it is built. Larger chunks,
  binary vectors or two-level retrieval lower this, at a cost in quality that the
  evaluation measures.
- The vectors of a full build come from the cluster, so the serving node needs no GPU for
  them. It embeds new theses through the model server, on the CPU when it has no GPU, and
  it runs the query encoder and the reranker there too. The fallback setup leaves the
  reranker out.

### 6.4 Open

- The storage at full scale and the form of the vector index, after the scaling test on
  the cluster ([0005](decisions/0005-batch-jobs-on-the-faculty-cluster.md)).
- Whether thesis texts may stay in the storage of the cluster during jobs, and a directory
  there for large data. These are questions for the administrators of the cluster.
- An account for 7 days on the large GPUs of gpulab (the queue `gpu-long-ksi`), asked of
  the coordinator of that account. Without it, jobs on these GPUs have 12 hours.
- The cost of the reranker and of embedding new theses on a CPU.
- How long an evaluation job at full scale takes to load the index builds of its set into
  its own PostgreSQL (section 5.4).

Two of these questions are answered. Thesis texts may lie in `/work` (section 4.2). The
account `ksiprj` gives 7 days on the large GPUs in `gpu-long-ksi`, where jobs of
partitions with a higher priority can preempt a job, and `gpu-ffa-long` gives 7 days on
8 L40S to every user, without preemption. Open questions of the cluster remain:

- The partition for the scaling test, whose job runs its own PostgreSQL in a container,
  and whether that is allowed on the nodes with L40S.
- Where the HNSW index of the whole catalog is built. It needs about 80 GB of memory
  (section 6.3), more than the 31 GB of the computer of the maintainer, and the serving
  node is not known.
- Whether an array of 8 jobs may hold the L40S of `gpu-ffa-long` for tens of hours.
  Until the administrators answer, a job takes one GPU.
- Whether the shards of passages of the whole catalog, read once by a job, belong in
  `/work` or in `/scratch`.

## 7. Crosscutting concepts

Concepts that more than one part of chapter 4 relies on. Each section collects the rules
in one place and points to where the parts apply them.

### 7.1 Registry

- The registry maps names with a version, such as `fuse.rrf.v1`, to searchers, steps,
  model adapters and the other replaceable parts of the core. Configuration refers to
  these names, never to import paths (section 4.1).
- A new searcher, step, index builder or model adapter is a new class in a module of its
  own, registered under a name by one line in `explorer.registrations`. The existing code
  changes only by that line
  (decision [0006](decisions/0006-search-core-with-replaceable-searchers.md)).
- Each interface defines its kind next to itself, such as `EMBEDDING` in
  `explorer.models.embedding`. A part is registered with a factory: the pydantic model of
  its parameters, the function that builds it, a small configuration for the contract
  suite of its kind, what it needs to run (PostgreSQL or a real model) and whether it is
  a fake model. `setups check` thus checks the parameters of a part without building it,
  so it loads no model.
- `explorer.registrations` imports the parts of the core, so it lies above every other
  module of the core. The registry lies just above the domain types and the base of the
  configuration models, so every interface can define its kind and every part its
  factory.
- `explorer_models_local` announces its in-process adapters by an entry point in the
  group `explorer.<kind>`, such as `explorer.embedding`. The registry imports such an
  adapter only when it builds one, so the core and the programs run without torch
  (decision [0004](decisions/0004-models-at-query-time.md)).

### 7.2 Versions, snapshots and fingerprints

Every result names what it came from, so that it can be repeated and so that a cache
never serves a result whose sources changed.

| Term | What it pins | Where it is recorded |
| --- | --- | --- |
| version of a thesis | the metadata and files of a record as the harvester saw them | the catalog, every chunk and index entry (section 4.2) |
| snapshot | the state of the catalog after one finished harvest | the catalog, the manifests of index builds, map versions |
| manifest of an index build | the index spec, the model and its revision, the revision of the entries, the snapshot of the catalog when the last run started, counts, where and when it was built | the table `indexes.builds` |
| fingerprint | a setup with its index builds and the revisions of their entries, or the configuration of the overview or of explanations | the results files of TREC runs, the keys of the caches of results, overviews and explanations |
| version of the evaluation set | the corpus, the queries and the judgments | `eval/`, frozen once a result was reported against it. `eval/README.md` names the parts that stay open, such as the dev part of v2 |

The setup loader reads the manifests again every few minutes, so an update of an index
build changes the fingerprints of its setups without a restart of the API (section 4.2).

### 7.3 Caches

| Cache | Key | Leaves the cache when |
| --- | --- | --- |
| results of a search, a few minutes in the schema `cache` | the normalized query, the language of the UI, the filters, the limit, the fingerprint of the setup | the time runs out. The visibility guard checks every hit |
| overviews, in `cache` | the normalized query, the filters, the language of the answer, the fingerprint of the setup and of the configuration of the overview | a cited thesis changes, is withdrawn or loses its public text |
| explanations, in `cache` | the pair of theses, the snapshot, the fingerprint of the configuration of explanations | one of the two theses changes, is withdrawn or loses its public text |
| embeddings of queries, in the API | the text of the query and the encoder: model, revision, prompt, dimension | the key changes with the encoder, so nothing has to be dropped |
| embeddings of chunks, in the batch tools | a hash of the text, the chunking and the encoder: model, revision, prompt, dimension | a changed text, chunking or encoder gets a new key |
| the topic map, in browsers over HTTP | the map version | whenever the browser drops it. A map version does not change, so it may stay for a long time. The list of hidden theses is a response of its own that browsers keep only briefly |

The API is the only writer of the schema `cache`. It drops overviews and explanations both
when it reads them and in a periodic cleanup (chapter 3).

The first version has no cache of search results and no cache of embeddings of chunks.
Both are later extensions (chapter 1, scope of the first version).

### 7.4 Visibility

What DSpace does not publish, the system neither finds nor shows (goal 3 in chapter 1).
Several parts carry this rule:

- The catalog keeps the access status of every version and reads it again in each periodic
  full run (section 4.2).
- The visibility guard checks every result against the current catalog, cached results
  included. It drops theses the catalog does not list as public now, chunks of older
  versions and body chunks of theses whose text DSpace locked or put under embargo after
  indexing (section 4.1).
- Next to the map, the API sends a list of theses withdrawn or locked since its snapshot,
  which the web UI hides, and the neighbors of a thesis pass the visibility guard (section 4.3).
- Explanations check both theses before generation. Overviews use only the results of the
  search, which already passed the guard (sections 4.3 and 5.5).
- Cached overviews and explanations leave the cache when a cited thesis changes, is
  withdrawn or loses its public text (section 7.3).
- Text extraction drops the stored texts and PDFs, the chunker the chunks and each builder
  its entries of versions that are gone and of texts that are no longer public, in their
  next runs. Deletion has no deadline, because the guard hides them first, and backups are
  not cleaned (section 4.2).

### 7.5 Query safety and protection of content

- The query safety check runs before every searcher, for the web UI and the API alike, and
  a setup cannot switch it off. It stops or limits a query that looks for problematic
  places in theses, such as personal data (section 4.1).
- The safety gate of the overview checks the chunks before they reach the LLM and the
  answer after verification, and it cannot be switched off either (section 4.3).
- Lexical search over metadata chunks only is a variant that keeps lexical search away
  from personal data in full text (decision [0007](decisions/0007-language-handling.md)).
- The API returns chunks, not PDFs. Paging has a limit, and there is no bulk export.
- What the checks refuse waits for the supervisor.

### 7.6 Access and protection against overload

The API is designed as public, for the web UI, scripts and later AI assistants through
MCP. Every query costs computation: the embedding of the query, the reranker, and for an
overview calls of an LLM. The key of e-INFRA has an unofficial limit of 4 parallel
requests.

- The reverse proxy limits requests per IP address, the size of a request and the length
  of a query.
- The API has its own limits for expensive endpoints (overview, explanations), a cap on
  parallel work on the GPU, a queue for calls of the LLM sized by the limit of the
  provider, and timeouts.
- The caches of section 7.3 lower the load.
- An optional API key allows a larger volume. The endpoints for maintainers and operators
  (the list and the choice of setups, the trace, the maintainer pages, the state of
  synchronization) sit behind a login.
- The first version has no login, no API key and no limits of requests by IP address or
  for expensive endpoints. These are later extensions (chapter 1, scope of the first
  version).
- The version of the API is in its path (`/v1`), and an OpenAPI specification describes
  it, so that a change does not break clients.
- Logs of queries keep only the text of the query, the time and the setup, without the IP
  address and for a limited time. The same holds for the access log of the reverse proxy:
  it never keeps the text of a query next to an IP address. The scope waits for the
  supervisor.

### 7.7 Languages

- Each chunk gets its language from its own text when the lexical builder indexes it, by
  the detector that its index spec names. A query gets its language by the detector that
  its setup names. Both are parts of the kind `language` (section 4.1, decision
  [0008](decisions/0008-language-detector-as-a-replaceable-part.md)), and the lexical
  builder is a later extension. The thesis keeps the language of its metadata for filters
  and display (section 4.2).
- Czech and English are full languages. Slovak chunks get their own lemmatizer, but the
  query analyzer chooses only Czech or English, and the evaluation reports no separate
  result on Slovak queries. The lexical index builder and the query analyzer share one lemmatizer per
  language (sections 4.1 and 4.2).
- The query analyzer returns a language with a confidence, or no language. The fusion knows
  which branches could see a candidate, and the overview answers in the language of the UI
  unless the query is clearly in another one (sections 4.1 and 4.3,
  decision [0007](decisions/0007-language-handling.md)).
- The texts of the web UI can be replaced easily, Czech and English first. A Slovak UI is
  a later detail.

### 7.8 Reference outputs of models

An index holds vectors that one version of a model and its libraries computed. When another
version computes differently, queries stop matching the index and search gets worse without
any error. Reference outputs catch that
(decision [0021](decisions/0021-models-live-services-and-regression-in-ci.md)).

- Reference outputs are texts written by hand, each embedded as a query or as a chunk, with
  the vector that an encoder gave it. `explorer.models.reference` holds the texts: three
  queries and four chunks in Czech, Slovak and English, the last chunk longer than 512
  tokens, so a change of truncation shows too. `compute_reference_outputs(encoder)` embeds
  them. `check_reference_outputs(encoder, reference, source)` embeds the texts of
  a reference again and raises `ConfigurationError` when a cosine, computed in float32
  after normalization, is below 0.999. Both work with any EmbeddingProvider, the fake
  encoder included.
- The stored form is the pydantic model `ReferenceOutputs`, in JSON:

  ```json
  {"outputs": [{"kind": "query", "text": "vliv sucha na výnosy pšenice",
                "vector": [-0.034963, 0.016388, ...]}, ...]}
  ```

  Vectors are rounded to six decimals. The files in
  `explorer_models_local/reference_outputs/`, one per registered name such as
  `embed.bge-m3.v1.json`, add the keys `model` and `revision`. The CI job `models` keeps
  the downloaded models in its cache under a hash of these files.
- An in-process adapter checks its file when it is built, so a program that uses it exits
  with 78 on a mismatch, on the CPU and the GPU alike. The registered name pins the model
  and its revision: BGE-M3 at another revision gets another name.
- The manifest of an index build keeps the `ReferenceOutputs` that its encoder computed
  during the build. The setup loader checks the query encoder against them with
  `check_reference_outputs`, so an index built before the files were refreshed is caught
  too.
- `python -m explorer_models_local.refresh` computes the file of BGE-M3 again on the CPU. It
  runs only after a deliberate upgrade of the model or its libraries, and the index builds
  with the old vectors are then built again. `python -m explorer_models_local.download`
  downloads the models that the files name.
- A model in the process computes on the CPU or with CUDA, as `device` in the section
  `[models]` of the deployment configuration says. `EncoderCache` in
  `explorer.models.embedding` builds each encoder once and adds the device to the parameters
  of every encoder that runs a model, so a build on the GPU and the API on the CPU use the
  same index spec. BGE-M3 computes in float16 with CUDA, like experiment 05, and in float32
  on the CPU, and the adapter normalizes the vectors in float32. On the notebook the two
  differ by at most 0.00035 in a component, a cosine of 0.999999. A model that neither the
  cache of Hugging Face nor the network gives raises `Unavailable`, so the program exits
  with 75.

## 8. Variability

Each point of variation has an interface, its variants and a time when the choice is
bound:

- configuration: a file of the repository, such as a setup, an index spec, a chunking, or
  the configuration of the overview, of explanations or of a map build. `setups check`
  checks setups,
- deployment: the deployment configuration,
- code: a new class that the registry knows under a name.

No variant is implemented yet. The table lists the variants of the first implementation,
and "later" marks those that the design only allows. The last column names the tactic of
modifiability that keeps a change in one place: encapsulation (the variants hide behind
one interface), restricted dependencies (the core never imports torch, and its
subpackages form layers, checked as decision
[0011](decisions/0011-direction-of-dependencies.md) says) and deferred binding
(configuration chooses a variant by its name, the code does not).

| Point of variation | Interface | Variants | Bound at | Cost of a new variant | Tactic |
| --- | --- | --- | --- | --- | --- |
| whole search | Searcher | PipelineSearcher, DSpace searcher, later another engine or a model with its own index | code, then configuration | one searcher class, optionally an index builder, and a setup | encapsulation, restricted dependencies, deferred binding |
| candidate source | Step | dense vectors, lexical (BM25) over lemmas, metadata chunks only, learned sparse weights, another searcher | configuration, a new kind in code | a step class, for a source with its own index also an index builder, then an index build and a setup | encapsulation, restricted dependencies, deferred binding |
| other steps | Step | fusion (weighted RRF, weighted sum of normalized scores, how a missed and a blind branch count), aggregation (best chunk, sum or mean of the n best chunks), passage selection, filter, router | configuration, a new method in code | one step class and a setup | encapsulation, deferred binding |
| weights, depths, chunks per thesis | setup | any value | configuration | a new setup file, no new index build | deferred binding |
| query analysis | QueryAnalyzer | Czech or English with a confidence, or no language, later translation of the query as a step | configuration, a new language in code | a lemmatizer and a change of the analyzer for a new language | encapsulation |
| lemmatizer | Lemmatizer | simplemma for Czech, Slovak and English, UDPipe as an optional variant | configuration, a new lemmatizer in code | new lexical index builds, and a class for a lemmatizer that is not there yet | encapsulation, deferred binding |
| language detector | LanguageDetector | `language.simplemma.v1` | configuration: the setup for queries, the index spec of a lexical build for chunks | a class registered under a name, a new setup, new lexical index builds | encapsulation, deferred binding |
| embedding model | EmbeddingProvider, index spec | BGE-M3, Qwen3-Embedding-4B | configuration | an index spec, a setup, the model on the model server and a new index build, a cluster job at full scale | encapsulation, deferred binding |
| reranker | Reranker | cross-encoders such as bge-reranker-v2-m3, later an LLM | configuration, an LLM reranker in code | a setup and the model on the model server. An LLM reranker needs a step class or a Reranker adapter over LLMProvider | encapsulation, deferred binding |
| where models run | model adapters | in process, our own model server, later TEI or vLLM | deployment | the deployment configuration, new adapters only for a server with other endpoints | encapsulation |
| chunking | chunking | chunks of up to 1,000 characters, larger ones to compare | configuration | new chunks and new index builds over them | deferred binding |
| text of a thesis | Extractor | the text file of DSpace, own extraction from the PDF, later OCR | code | an extractor class, then new chunks and index builds for the theses it covers | encapsulation |
| query safety check | small checks | the checks chosen by configuration, while the check itself cannot be switched off | configuration, a new check in code | a check class | encapsulation, deferred binding |
| LLM | LLMProvider | e-INFRA, a self-hosted LLM | configuration | the configuration of the overview, of explanations or of the map build | encapsulation, deferred binding |
| verifier | Verifier | an LLM, later a small NLI model | configuration, an NLI model in code and deployment | for an NLI model a Verifier adapter and the model on the model server | encapsulation |
| overview and explanations | OverviewMethod, Gate, Explainer | the default method with citations, the gates of section 4.3, the default explainer | configuration, a new method, gate or explainer in code | a class and the configuration of the overview or of explanations | encapsulation, deferred binding |
| topic map | MapStep, thesis representation | projection, clustering and labels, thesis vectors as the mean of chunk vectors or as the vector of the abstract | configuration of the map build, a new step in code in `explorer_batch` | a map step class and a new map build | encapsulation, deferred binding |
| what a deployment serves | deployment configuration | the default setup or the fallback setup without the reranker, the map version, the overview on or off | deployment | one line and a restart of the API | deferred binding |
| batch compute | Cluster jobs | the MFF cluster with SLURM, MetaCentrum with PBS | deployment | job scripts for the other scheduler | encapsulation |

The public web UI knows only the default setup and offers no choice of variants (goal 2
in chapter 1). Maintainers choose setups through the CLI, and behind a login through the
API and the maintainer pages of the web UI. Every other variant is chosen in
a configuration file or in the deployment.

## 9. Quality scenarios

The quality goals of chapter 1 and the scenarios that check them:

| Goal | Scenarios |
| --- | --- |
| 1. Replaceable and comparable parts | S1 to S5, S7 |
| 2. Simple for users | S1 to S4, S7, in which the public UI stays unchanged |
| 3. Faithful to the source | S6 |
| 4. Reproducible | S5, S8 |
| 5. Fast and affordable | S9, and the hardware a full index needs (chapter 6) |
| 6. Operable by one person | none, because no serving node is fixed (chapter 6). Synchronization and index updates are designed to run without a maintainer (UC10) |

Each scenario has six parts: who or what causes it (source), what happens (stimulus),
which part of the system it reaches (artifact), in which situation (environment), what
the system does (response) and how the response is measured (response measure). In
every change scenario (S1 to S4 and S7) the API, the web UI and the evaluation tool stay
unchanged. The thesis carries these out and counts the files and lines they change. The
other scenarios have the measure in their row.

| # | Source | Stimulus | Artifact | Environment | Response | Response measure |
| --- | --- | --- | --- | --- | --- | --- |
| S1 | maintainer | compares a new embedding model with the same chunking (Qwen3-Embedding-4B) | index spec, setup, index builds | development, the full build on the cluster | a new index spec and setup, an index build, an evaluation run | no line of code. The model gives 2,560 dimensions, more than pgvector indexes in full precision (2,000), so the dense builder has to store vectors in half precision (halfvec, up to 4,000). The storage decision still has to confirm that |
| S2 | maintainer | tries another cross-encoder as reranker | setup | development | a new setup and an evaluation run | one new setup file, no line of code. In operation the model server also loads the model |
| S3 | maintainer | adds a whole search: the search of DSpace | search core | development | a searcher class in a new module, registered under a name, and a setup that uses it | new files and the registration of the new class, no other existing file changes |
| S4 | maintainer | adds a candidate source with its own index: learned sparse weights | search core, index builders | development, the full build on the cluster | a step class and an index builder in new modules, an index build, a setup | as in S3 |
| S5 | maintainer | compares two setups | evaluation tool | development, a frozen version of the evaluation set | `eval run` with both setups writes their TREC runs and results files and scores them | one command, shared steps run once |
| S6 | DSpace | withdraws a thesis, corrects it or locks its text | catalog, index builds, caches, topic map | operation | a withdrawn thesis is no longer found or shown: search, overview, explanations, map, neighbors. A corrected thesis shows only in its new version. A locked text is no longer found or quoted, the thesis stays findable by its metadata and leaves the map | hidden from the first synchronization run that sees the change, at the latest from the periodic full run. Deleted in the next runs of the extractor, the chunker and the builders, with no deadline. Backups are not cleaned (section 4.2) |
| S7 | maintainer | switches the overview to another LLM | configuration of the overview | development or operation | the overview uses the new model, cached overviews of the old configuration are no longer served | no line of code, the fingerprint of the overview changes |
| S8 | reviewer of the thesis | repeats a reported result | setup, index builds of the version, evaluation set | the same frozen version, the same index builds, the same adapters on the same kind of hardware | the same TREC run | identical rankings for setups whose models are self-hosted and pinned, apart from ties that another float precision can reorder. A setup with a model from e-INFRA records the model and the date, and a result that must repeat uses a self-hosted pinned model instead (decision 0004) |
| S9 | user | sends a query | API with the default setup | the hardware that is available, without other load: Docker Compose on the computer of the maintainer over the corpus of an evaluation set, and a job on the cluster with its own PostgreSQL over the index of the whole university | the ranked theses | the results within a few seconds (UC1) for 95 % of the queries of the evaluation set. Each result names the hardware and the number of chunks in the index, because no serving node is fixed (chapter 6) |

## 10. Decisions

| Record | Decision |
| --- | --- |
| [0001](decisions/0001-languages-and-stack.md) | Python 3.13 and FastAPI, TypeScript and React, PostgreSQL with pgvector |
| [0002](decisions/0002-containerization.md) | Docker Compose is how the system runs |
| [0003](decisions/0003-engineering-quality.md) | engineering quality and its enforcement |
| [0004](decisions/0004-models-at-query-time.md) | models behind interfaces, adapters in process or over HTTP, one model server for all programs in deployment |
| [0005](decisions/0005-batch-jobs-on-the-faculty-cluster.md) | heavy batch jobs on the faculty cluster, results come back as files |
| [0006](decisions/0006-search-core-with-replaceable-searchers.md) | a whole search behind the searcher interface, the default searcher as a tree of steps from a TOML setup, new parts as named classes in the registry |
| [0007](decisions/0007-language-handling.md) | the language of each chunk from its text, Czech and English as full languages and Slovak only for chunks, queries with no language, the default handling of the lexical branch left to the evaluation |
| [0008](decisions/0008-language-detector-as-a-replaceable-part.md) | the language detector as a part of the registry, named by the setup for queries and by the index spec of a lexical build for chunks |

Numbers up to 0009 are reserved for architecture decisions. Planned: storage at full
scale, after the scaling test on the cluster.

## 11. Glossary

These are working names, the final naming is still open.

| Term | Meaning |
| --- | --- |
| Thesis | one thesis record in DSpace: metadata, files, extracted text, document version |
| Catalog | the system's record of all theses: versions, metadata, files, access status, supervisors, twin groups and runs of batch commands |
| Chunk | a searchable piece of a thesis: a passage of the body, or a metadata chunk with the title, keywords and abstract in one language, as in the experiments. Text unit is the working name for this general notion |
| Searcher | the interface of a whole search: query, filters and a limit in, ranked theses out |
| PipelineSearcher | the default searcher, which runs the step tree of a setup |
| Setup | a named configuration of a searcher. For the default searcher it is a tree of steps |
| Fallback setup | the setup without the reranker that a node without a GPU serves instead of the default setup |
| Step | one node of that tree: candidate source, fusion, aggregation, passage selection, reranking, filter or router |
| Branch | the part of a step tree that feeds one input of a fusion |
| Candidate | a chunk or a thesis passed between steps, with its score and rank in each branch, its language and the branches that could see it |
| Fingerprint | a hash of a normalized configuration. For a setup it includes the ids of its index builds with the revisions of their entries. Overviews and explanations have fingerprints of their own configurations. Every result records the fingerprints it depends on |
| Search strategy | the term of the assignment and of earlier documents for how ranking sources combine. Here it is the step tree of a setup |
| Query analyzer | turns the query text into a query with language and its confidence, lemmas and embeddings |
| Platform wrapper | the part of the core that runs around every searcher: query safety check, query analysis, filters, visibility guard, chunks on request, trace, result cache |
| Query safety check | small checks before every searcher that stop or limit a query looking for problematic places in theses |
| Visibility guard | drops from every result what is not public now: withdrawn theses, chunks of older versions, body chunks of theses whose text was locked |
| Trace | the record of what each step returned and how long it took |
| Index spec, index build | what an index is built from (a chunking, an encoder or analyzer) and one built instance, recorded with an index manifest (model, revision, snapshot, counts) |
| Registry | the list of named searchers, steps, index builders, model adapters and the other replaceable parts of the core that a configuration can refer to |
| Snapshot | the state of the catalog after one finished harvest |
| SyncRun | one run of synchronization with its recorded outcome. A harvest that a stopped run leaves unfinished continues in the next run |
| Harvest | one pass over OAI-PMH: the records changed since the start of the last finished harvest, or every record in a full harvest, which also withdraws what OAI no longer lists and checks the pages of the theses in scope |
| Access status | what DSpace publishes of a thesis now: public, text locked (metadata only) or withdrawn |
| Scope | the theses that get texts, chunks and indexes, a list of ids named by the deployment configuration. The catalog holds every thesis |
| Twin group | records of one work: a recognized rigorous thesis with its original thesis, or the records of several attempts to defend one thesis |
| Extractor | gets the text of a thesis version: the text file of DSpace, the PDF itself, later OCR |
| Lemmatizer | turns the words of one language into their base forms, for lexical indexes and queries |
| Language detector | finds the language of a text among candidate languages, with a confidence, or decides that the text has none |
| NeighborGraph | precomputed top-k similarity edges between theses |
| TopicMap | precomputed, versioned 2D layout of the corpus with labeled clusters |
| Thesis representation | the configuration that turns a thesis into one vector for the map and the neighbor graph, independent of the search setups |
| Map step | one replaceable step of the map builder, such as projection, clustering or labels |
| Artifact | the stored output of one map step, with its id and parameters. Chapter 9 uses the word in its other sense: the part of the system a change scenario reaches |
| Overview method | the replaceable procedure that makes an overview from a query, filters and a setup |
| Explainer | the replaceable procedure that makes the explanation of a neighbor edge |
| Explanation | generated text describing what two neighboring theses share, always cached |
| Overview | verified generated answer to a question, grounded in cited theses |
| Gate | a small replaceable check that lets an overview through or stops it with a reason |
| EmbeddingProvider, SparseEncoder, Reranker, LLMProvider, Verifier | small interfaces hiding which model runs where |
| Reference outputs | texts written by hand with the vectors that one encoder gave them, which every program and index manifest compares (section 7.8) |

### Abbreviations and tools

| Abbreviation | Meaning |
| --- | --- |
| BGE-M3 | the multilingual embedding model of BAAI that the experiments found best. It gives one dense vector per passage and also weights of its tokens |
| BM25 | the usual ranking formula of lexical search. It scores a chunk by the query words it contains, weighted by how rare each word is in the corpus |
| C4 | a way of drawing software architecture in four levels of zoom: context, containers, components and code |
| CLI | a program run from the command line |
| HNSW | the graph index that pgvector uses to find the nearest vectors without comparing a query with every vector |
| HPC | high-performance computing, here the MFF cluster for batch jobs |
| LLM | large language model, used for the overview, the explanations and relevance judgments |
| MCP | Model Context Protocol, a standard way for AI assistants to call tools such as a search API |
| MFF | the Faculty of Mathematics and Physics of Charles University |
| NLI | natural language inference: a model decides whether one text follows from another |
| OAI-PMH | the standard protocol through which repositories hand out their metadata page by page. xoai is the metadata format DSpace offers in it |
| OpenAPI | a machine-readable description of a REST API. The web UI generates its API client from it |
| PBS | the job scheduler of MetaCentrum. A job is a script with its resource needs, submitted with `qsub` |
| pgvector | the PostgreSQL extension for vectors and nearest-neighbor search |
| RRF | reciprocal rank fusion. Each list gives a candidate 1/(k + rank), where k is a constant, usually 60, and the fusion adds these up |
| SLURM | the job scheduler of the MFF cluster, the same role as PBS. Jobs are submitted with `sbatch` |
| TEI, vLLM | servers from other projects that run models behind an HTTP API: Text Embeddings Inference from Hugging Face for embeddings and rerankers, vLLM mainly for LLMs. Either can replace our own model server |
| TOML | a plain text format for configuration files |
| TREC | Text REtrieval Conference, a long series of evaluation campaigns for search. Its formats are used here: a TREC run lists the ranked results of each query, qrels hold the relevance judgments |
| UC | a use case from [use-cases.md](use-cases.md), for example UC1 |
| uv | the Python tool that manages the packages and dependencies of the workspace |
