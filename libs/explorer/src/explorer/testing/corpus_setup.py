"""The setup `corpus`, which searches the build of `SyntheticCorpus` with the fake encoder."""

from pathlib import Path

from explorer.testing.corpus import CORPUS_INDEX

CORPUS_SETUP_NAME = "corpus"

_CONTENT = f"""
name = "{CORPUS_SETUP_NAME}"
output = "theses"

[steps.chunks]
type = "source.dense.v1"
index = "{CORPUS_INDEX.name}"

[steps.theses]
type = "aggregate.best.v1"
input = "chunks"

[query_language]
type = "language.simplemma.v1"
"""


def write_corpus_setup(folder: Path) -> Path:
    """Write the file of the setup `corpus` into `folder` and return its path.

    The setup finds the chunks closest to the query in the build of `CORPUS_INDEX` and ranks
    the theses by their best chunk. That index embeds with the fake encoder, so the loaded
    setup names it in `fake_parts`.
    """
    path = folder / f"{CORPUS_SETUP_NAME}.toml"
    path.write_text(_CONTENT, encoding="utf-8")
    return path
