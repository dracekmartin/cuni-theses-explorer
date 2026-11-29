"""Text extraction: the text files of DSpace in the storage, as the catalog asks for them.

The storage holds exactly the texts that the catalog lists. Extraction deletes the text of
a version that is gone, of a text that is no longer public or of a thesis outside the
scope, and downloads a missing one. A stored file is the record that its unit of work is
done.
"""

import hashlib
import logging
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Protocol

from explorer.domain import BodyText
from explorer.texts.storage import TextStorage

_logger = logging.getLogger(__name__)


class FileSource(Protocol):
    """Where the files come from, as the client in `explorer.harvest.dspace` does."""

    def download(self, url: str) -> bytes | None:
        """Return the content of a file, or None when DSpace does not hand it out."""
        ...


def extract_texts(
    source: FileSource,
    storage: TextStorage,
    texts: Sequence[BodyText],
    stopping: Callable[[], bool],
    counts: Counter[str],
) -> bool:
    """Bring the storage in step with the texts of the catalog. Return False when stopped early.

    A file whose size or MD5 differs from the catalog is not stored, the next run tries it
    again. `counts` grows with what the run did.
    """
    if removed := storage.remove_partial():
        _logger.info("deleted %d temporary files of a killed run", removed)
    # An empty list means a catalog before its first synchronization, not a university
    # without public texts.
    if not texts:
        _logger.warning("the catalog lists no text, no stored text is deleted")
        return True
    wanted = {(text.thesis_id, text.version) for text in texts}
    for thesis_id, version in sorted(storage.stored() - wanted):
        if stopping():
            return False
        storage.delete(thesis_id, version)
        counts["deleted"] += 1
    for text in texts:
        if storage.has(text.thesis_id, text.version):
            continue
        if stopping():
            return False
        content = source.download(text.url)
        if content is None:
            _logger.info("DSpace did not hand out the text of %s %d", text.thesis_id, text.version)
            counts["not_handed_out"] += 1
        elif not _matches(content, text):
            _logger.warning(
                "the text of %s %d differs from the catalog", text.thesis_id, text.version
            )
            counts["mismatched"] += 1
        else:
            storage.write(text.thesis_id, text.version, content)
            counts["extracted"] += 1
    return True


def _matches(content: bytes, text: BodyText) -> bool:
    if len(content) != text.size:
        return False
    return text.md5 is None or hashlib.md5(content, usedforsecurity=False).hexdigest() == text.md5
