"""How `explorer-batch chunk` splits a text into chunks and finds the language of each chunk.

A chunk is a passage of a thesis that search turns into a vector and ranks on its own. The
split repeats the setup bge-m3-semantic of `experiments/05-search-v1` (a setup is one
configured way to search), so a comparison with the results of that experiment uses the
same chunks, except that the split drops control characters, which changes the chunks of
285 of the 5,029 texts of v1. A sentence ends with a full stop, an exclamation mark or
a question mark followed by whitespace. Sentences join into chunks up to a limit of
characters, and a sentence longer than the limit is cut at the limit.
"""

import re
from pathlib import Path

from pydantic import Field

from explorer.config import ConfigModel, load_toml
from explorer.domain import ConfigurationError, Language
from explorer.texts.languages import detect_language_and_share

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
# Control characters of C0 other than tab, line feed and carriage return. PostgreSQL refuses
# NUL in a text column. In the texts of v1 the others mostly stand for letters of a broken
# font of the PDF, such as `n\x01kolika`, so deleting them keeps the word whole. Those that
# Python counts as whitespace become a space instead, so that they still part words and
# sentences.
_SPACING_CONTROLS = re.compile(r"[\x0b\x0c\x1c-\x1f]")
_OTHER_CONTROLS = re.compile(r"[\x00-\x08\x0e-\x1b]")


class ChunkingConfig(ConfigModel):
    """The settings of one chunking, from a file such as `config/chunkings/sentences_1000.toml`.

    `explorer-batch chunk` keeps the chunks of a chunking in the PostgreSQL schema
    `chunks_<name>`, so changed settings need a new name.
    """

    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,40}$")
    max_chars: int = Field(ge=100, le=10_000)
    languages: tuple[Language, ...] = Field(min_length=1)


def load_chunking(path: Path) -> ChunkingConfig:
    """Return the chunking of a TOML file, which has to be named after the chunking."""
    chunking = load_toml(path, ChunkingConfig)
    if path.stem != chunking.name:
        raise ConfigurationError(f"{path}: name the file {chunking.name}.toml")
    return chunking


def split_text(text: str, max_chars: int) -> list[str]:
    """Return the chunks of a text, each at most `max_chars` long and none empty.

    Control characters of C0 other than tab, line feed and carriage return leave the text
    first: those that Python counts as whitespace become a space and the others are deleted.
    A text without them splits as it is.
    """
    text = _OTHER_CONTROLS.sub("", _SPACING_CONTROLS.sub(" ", text))
    chunks: list[str] = []
    current = ""
    for part in _SENTENCE_END.split(text):
        sentence = part.strip()
        if not sentence:
            continue
        if current and len(current) + 1 + len(sentence) > max_chars:
            chunks.append(current)
            current = ""
        while len(sentence) > max_chars:
            # The cut can fall next to whitespace, which the chunk does not keep.
            if piece := sentence[:max_chars].strip():
                chunks.append(piece)
            sentence = sentence[max_chars:]
        current = (f"{current} {sentence}" if current else sentence).strip()
    if current:
        chunks.append(current)
    return chunks


def detect_language(text: str, languages: tuple[Language, ...]) -> Language | None:
    """Return the language of a chunk among `languages` or None, by `detect_language_and_share`.

    Queries get their language by the same rule.
    """
    return detect_language_and_share(text, languages)[0]
