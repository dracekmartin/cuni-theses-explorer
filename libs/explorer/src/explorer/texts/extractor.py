"""`explorer-batch extract` calls `extract_texts`, which downloads the texts of theses.

The catalog, the copy of the DSpace records that `explorer-batch sync` keeps in PostgreSQL,
lists the texts that search needs: for each public thesis, the text file that DSpace made
from the PDF of its current version. The catalog numbers the versions of a thesis and adds
one whenever the DSpace record changes. A deployment, one installation with its own TOML
file in `config/deployment/`, can limit the theses to a list of ids, its scope.

`extract_texts` makes `TextStorage` hold exactly those texts. It deletes a text that the
list no longer names, such as an old version or a text that DSpace no longer hands out to
the public, and downloads a missing one. A stopped run keeps every file it finished, and
the next run continues with the rest.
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
    """What `extract_texts` downloads the files from, `DspaceClient` outside the tests."""

    def download(self, url: str) -> bytes | None:
        """Return the content of a file, or None when DSpace does not hand it out."""
        ...


def extract_texts(
    source: FileSource,
    storage: TextStorage,
    texts: Sequence[BodyText] | None,
    stopping: Callable[[], bool],
    counts: Counter[str],
) -> bool:
    """Make the storage hold exactly the listed texts and return False if the run stopped early.

    `texts` is the list from `explorer.catalog.texts.list_body_texts`. With None, which the
    catalog returns when it cannot name the texts to keep, the run deletes only the
    temporary files of a killed run and extracts nothing. An empty list deletes every stored
    text. A file whose size or MD5 differs from the catalog is not stored, and the next run
    tries it again. `counts` gets the number of texts deleted, extracted, not handed out and
    mismatched, and the batch command saves them with the record of its run in the database.
    """
    if removed := storage.remove_partial_files():
        _logger.info("deleted %d temporary files of a killed run", removed)
    if texts is None:
        _logger.warning("the catalog names no texts to keep, nothing is extracted or deleted")
        return True
    wanted = {(text.thesis_id, text.version) for text in texts}
    for thesis_id, version in sorted(storage.stored_versions() - wanted):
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
        elif not _matches_catalog(content, text):
            _logger.warning(
                "the text of %s %d differs from the catalog", text.thesis_id, text.version
            )
            counts["mismatched"] += 1
        else:
            storage.write(text.thesis_id, text.version, content)
            counts["extracted"] += 1
    return True


def _matches_catalog(content: bytes, text: BodyText) -> bool:
    if len(content) != text.size:
        return False
    return text.md5 is None or hashlib.md5(content, usedforsecurity=False).hexdigest() == text.md5
