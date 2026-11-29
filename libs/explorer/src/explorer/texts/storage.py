"""The stored texts of theses, one compressed file for each version, in the file storage.

This is the boundary module for the files of texts. The storage writes a temporary file in the
same folder, flushes it to disk and renames it, so a file that exists is whole.
"""

import gzip
import hashlib
import os
import re
from pathlib import Path
from urllib.parse import quote, unquote

from explorer.domain import ThesisId, Version

_SUFFIX = ".txt.gz"
_PARTIAL = ".part"
_NAME = re.compile(r"(?P<id>.+)\.v(?P<version>\d+)\.txt\.gz")


class TextStorage:
    """The folder `texts` of the file storage, sharded by a hash of the id of a thesis."""

    def __init__(self, files: Path) -> None:
        self._folder = files / "texts"

    def path(self, thesis_id: ThesisId, version: Version) -> Path:
        """Return where the text of a version lies, whether it exists or not."""
        # The id of a thesis contains a slash, the quoted id none.
        shard = hashlib.sha256(thesis_id.encode("utf-8")).hexdigest()[:2]
        return self._folder / shard / f"{quote(thesis_id, safe='')}.v{version}{_SUFFIX}"

    def has(self, thesis_id: ThesisId, version: Version) -> bool:
        """Return whether the text of a version is stored."""
        return self.path(thesis_id, version).is_file()

    def write(self, thesis_id: ThesisId, version: Version, content: bytes) -> None:
        """Store the text of a version as DSpace gave it."""
        path = self.path(thesis_id, version)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + _PARTIAL)
        with partial.open("wb") as file:
            file.write(gzip.compress(content, mtime=0))
            file.flush()
            os.fsync(file.fileno())
        partial.replace(path)

    def read(self, thesis_id: ThesisId, version: Version) -> str | None:
        """Return the text of a version, decoded as UTF-8 with Unix line ends, if it is stored."""
        try:
            compressed = self.path(thesis_id, version).read_bytes()
        except FileNotFoundError:
            return None
        content = gzip.decompress(compressed)
        # Bytes that are not UTF-8 become a replacement character, as in experiment 05.
        text = content.decode("utf-8", errors="replace")
        return text.replace("\r\n", "\n").replace("\r", "\n")

    def delete(self, thesis_id: ThesisId, version: Version) -> None:
        """Delete the text of a version, if it is stored."""
        self.path(thesis_id, version).unlink(missing_ok=True)

    def stored(self) -> set[tuple[ThesisId, Version]]:
        """Return the versions whose texts are stored."""
        found: set[tuple[ThesisId, Version]] = set()
        for path in self._folder.glob(f"*/*{_SUFFIX}"):
            match = _NAME.fullmatch(path.name)
            if match is not None:
                found.add((ThesisId(unquote(match["id"])), Version(int(match["version"]))))
        return found

    def remove_partial(self) -> int:
        """Delete the temporary files that a killed run left behind and return their number."""
        partial = list(self._folder.glob(f"*/*{_PARTIAL}"))
        for path in partial:
            path.unlink(missing_ok=True)
        return len(partial)
