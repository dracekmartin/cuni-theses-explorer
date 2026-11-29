"""How a text is split into chunks, and the language of each chunk.

The split follows the setup bge-m3-semantic of experiment 05, so that a regression against
its results compares the same chunks. A sentence ends with a full stop, an exclamation mark
or a question mark followed by whitespace. Sentences join into chunks up to a limit, and
a sentence longer than the limit is cut at the limit.
"""

import re
from pathlib import Path

import simplemma
from pydantic import Field

from explorer.config import ConfigModel, load_toml
from explorer.domain import ConfigurationError, Language

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
# The best language has to cover at least this share of the words.
_MIN_SHARE = 0.5
_UNKNOWN = "unk"


class ChunkingConfig(ConfigModel):
    """A file in `config/chunkings/`. Its name gives the schema `chunks_<name>`."""

    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,40}$")
    max_chars: int = Field(ge=100, le=10_000)
    languages: tuple[Language, ...] = Field(min_length=1)


def load_chunking(path: Path) -> ChunkingConfig:
    """Return the chunking of a file, whose name has to be the name of the chunking."""
    chunking = load_toml(path, ChunkingConfig)
    if path.stem != chunking.name:
        raise ConfigurationError(f"{path}: name the file {chunking.name}.toml")
    return chunking


def split_text(text: str, max_chars: int) -> list[str]:
    """Return the chunks of a text, none longer than `max_chars`, none empty."""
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
    """Return the language of a chunk, or None when it is not clearly one of `languages`.

    The best language has to cover at least half of the words, and more than any other
    language and more than the words that no language knows.
    """
    scores = simplemma.langdetect(text, lang=tuple(language.value for language in languages))
    unknown = next((share for code, share in scores if code == _UNKNOWN), 0.0)
    ranked = sorted(((share, code) for code, share in scores if code != _UNKNOWN), reverse=True)
    if not ranked:
        return None
    best_share, best = ranked[0]
    second_share = ranked[1][0] if len(ranked) > 1 else 0.0
    if best_share < _MIN_SHARE or best_share <= second_share or best_share <= unknown:
        return None
    return Language(best)
