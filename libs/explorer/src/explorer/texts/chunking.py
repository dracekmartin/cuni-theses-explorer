"""The split of a text into chunks, and the settings of a chunking that drive it.

The split repeats the setup bge-m3-semantic of `experiments/05-search-v1`, so a comparison
with the results of that experiment uses the same chunks. It differs in one point: control
characters leave the text before the split, which changes the chunks of 285 of the 5,029
texts of v1.
A sentence ends with a full stop, an exclamation mark or a question mark followed by
whitespace. Sentences join into chunks up to a limit of characters, and a sentence longer
than the limit is cut at the limit.
"""

import re
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator

from explorer.config import ConfigModel, load_toml
from explorer.domain import ConfigurationError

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

    `source` says what the chunks are made of. `body`, the default, splits the stored text of
    a thesis into chunks of at most `max_chars` characters. `metadata` makes the chunks of
    `build_metadata_chunks` from the catalog and takes no `max_chars`, because experiment 05
    kept each metadata chunk whole. `explorer-batch chunk` keeps the chunks of a chunking in
    the PostgreSQL schema `chunks_<name>`, so changed settings need a new name.
    """

    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,40}$")
    source: Literal["body", "metadata"] = "body"
    max_chars: int | None = Field(default=None, ge=100, le=10_000)

    @model_validator(mode="after")
    def _check_max_chars(self) -> Self:
        if self.source == "body" and self.max_chars is None:
            raise ValueError("a chunking of the body needs max_chars")
        if self.source == "metadata" and self.max_chars is not None:
            raise ValueError("a chunking of the metadata takes no max_chars")
        return self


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
    A text without them splits as it is. For example, `"One. Two three. Four!"` with
    `max_chars` 16 gives `["One. Two three.", "Four!"]`.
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
