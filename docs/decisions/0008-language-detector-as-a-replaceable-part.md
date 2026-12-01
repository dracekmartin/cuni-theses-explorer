# 0008: Language detector as a replaceable part

Date: 2026-12-01. Status: accepted. Replaces the sentence of decision 0007 that the chunker
detects the language of each chunk. The rest of decision 0007 stays.

## Context

Decision 0007 lets the chunker detect the language of each chunk and the query analyzer
the language of each query. Since 2026-12-01 both use one rule, `detect_language_and_share`
in `explorer.texts.languages`: the language whose dictionary of simplemma knows the largest
share of the words, at least one half and more than every other candidate. On the 1,528
queries of the evaluation set v1 it gives the language in which a query was written for
1,453, no language for 57 and another language for 18. Slovak is no candidate for
queries, so 9 of the 18 and 14 of the 57 are Slovak queries.

The rule lives in code, so the evaluation cannot compare it with another detector. The
query analyzer runs in the platform wrapper, outside the setup, so two setups cannot differ
in their detector, and the fingerprint of a setup does not record it. The chunker writes
the language of a chunk once. It keeps only the settings of its chunking (name, limit of
characters, languages), so a changed rule goes unnoticed and old chunks keep the language
of the old rule.

Only the lexical builder, which picks the lemmatizer of a chunk by its language, and the
fusion, which knows which branches could see a chunk, need the language of a chunk. The
dense builder does not read it.

## Decision

- A language detector is a part of the registry of its own kind, `language`. For a text and
  its candidate languages it returns one of them with a confidence between 0 and 1, or no
  language with the confidence 0. The first part, `language.simplemma.v1`, follows the
  rule of `explorer.texts.languages`, and its confidence is the share of the words that
  the language knows.
- A setup names the detector of its queries in the table `[query_language]`, with `type`
  and the parameters of the part. The setup loader adds the detector and its parameters
  with their defaults to the fingerprint of the setup. The query analyzer chooses among
  Czech and English with it, as decision 0007 says.
- The language of a chunk comes from the lexical index builder. Its index spec names the
  detector and the candidate languages, and the builder stores the language with its
  entries of the chunk. The fusion reads the language of a chunk from there. The chunker
  detects no language.
- The lexical builder is a later extension of the core. Until it exists, no part of the
  search reads the language of a chunk.

## Consequences

- The evaluation compares two setups that differ only in the detector of their queries.
  Two detectors of chunks need two lexical builds of one chunking, and the chunks and the
  dense builds stay as they are.
- Each setup names its detector, so the fingerprint of every setup changes once, when the
  setups start naming it. On 2026-12-01 no setup had a reported result, so the one setup
  file, `bge-m3-dense.toml`, gets the table.
- A setup can name another detector for its queries than its lexical index spec names for
  the chunks. The fusion then compares languages of two rules. Whether the setup loader
  refuses that is decided with the lexical builder.
- When the chunker stops writing a language, the key `languages` of a chunking loses its
  use, and the chunks of the schemas made before keep their column of languages. The
  chunker compares the settings of a chunking with those stored with its chunks, so
  a chunking without the key would not fit the schema made with it. How the chunker deals
  with the key and the column is decided with that change.

## Alternatives considered

- **The detector in the file of a chunking.** A chunking keeps its settings with its
  chunks, so the chunker would notice a changed detector. But another detector would need
  a new chunking, new chunks and new index builds of every kind, the dense builds too,
  although they do not read the language. A new key in the file would also make the
  chunker refuse the schema of every chunking made before it.
- **The rule fixed in code,** as before. Nothing can compare it with another detector, and
  a change of the rule reaches only the chunks of new versions.
