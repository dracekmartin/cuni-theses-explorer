"""The scope of processing: the theses that get texts, chunks and indexes.

The catalog holds every thesis. A deployment may name a file with the ids of a smaller set,
such as the corpus of an evaluation set, and this module reads it.
"""

import re
from pathlib import Path

from explorer.domain import ConfigurationError, ThesisId

# A handle of DSpace, such as 20.500.11956/184050, or the id of a synthetic thesis.
_ID = re.compile(r"\d+(\.\d+)*/\d+|fake-[A-Za-z0-9-]+")


def read_scope(path: Path) -> frozenset[ThesisId]:
    """Return the ids in a file, one per line. Empty lines and lines with `#` count for nothing."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as err:
        raise ConfigurationError(f"{path}: cannot read the scope ({err.strerror})") from err
    ids: set[ThesisId] = set()
    for number, line in enumerate(text.splitlines(), start=1):
        value = line.strip()
        if not value or value.startswith("#"):
            continue
        if not _ID.fullmatch(value):
            raise ConfigurationError(f"{path}:{number}: not an id of a thesis")
        ids.add(ThesisId(value))
    if not ids:
        raise ConfigurationError(f"{path}: the scope names no thesis")
    return frozenset(ids)
