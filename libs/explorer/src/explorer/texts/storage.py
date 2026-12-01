"""Thesis texts on disk, one gzip file per thesis version.

The catalog gives a thesis a new version whenever the metadata or the files of its DSpace
record change, except for the fields of access. A corrected text therefore arrives as a new
file, and `extract_texts`
deletes the file of the old version. A write goes to a temporary file that is flushed and
renamed, so a file under its final name is always complete. No other module reads or
writes these files.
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
    """The texts of one deployment, in the folder `texts` of its file storage.

    A text lies in `<files>/texts/<two hex digits>/<quoted id>.v<version>.txt.gz`, where
    `<files>` is the folder that the deployment configuration names in `files`. The two
    digits are the start of the SHA-256 of the id and spread the files over 256 folders.
    For example, version 2 of `20.500.11956/184050` lies in a file named
    `20.500.11956%2F184050.v2.txt.gz`.
    """

    def __init__(self, files: Path) -> None:
        self._folder = files / "texts"

    def path_of(self, thesis_id: ThesisId, version: Version) -> Path:
        """Return the path of the text of a version, whether the file exists or not."""
        shard = hashlib.sha256(thesis_id.encode("utf-8")).hexdigest()[:2]
        # The slash of a handle would make a folder, so `quote` turns it into %2F.
        return self._folder / shard / f"{quote(thesis_id, safe='')}.v{version}{_SUFFIX}"

    def has(self, thesis_id: ThesisId, version: Version) -> bool:
        return self.path_of(thesis_id, version).is_file()

    def write(self, thesis_id: ThesisId, version: Version, content: bytes) -> None:
        """Store the bytes that DSpace sent, gzipped but otherwise unchanged."""
        path = self.path_of(thesis_id, version)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + _PARTIAL)
        with partial.open("wb") as file:
            file.write(gzip.compress(content, mtime=0))
            file.flush()
            os.fsync(file.fileno())
        partial.replace(path)

    def read(self, thesis_id: ThesisId, version: Version) -> str | None:
        """Return the text of a version decoded from UTF-8 with Unix line ends, None if missing."""
        try:
            compressed = self.path_of(thesis_id, version).read_bytes()
        except FileNotFoundError:
            return None
        content = gzip.decompress(compressed)
        # Replacing bad bytes as experiments/05-search-v1 did keeps its chunks comparable.
        text = content.decode("utf-8", errors="replace")
        return text.replace("\r\n", "\n").replace("\r", "\n")

    def delete(self, thesis_id: ThesisId, version: Version) -> None:
        """Delete the text of a version, if it is stored."""
        self.path_of(thesis_id, version).unlink(missing_ok=True)

    def stored_versions(self) -> set[tuple[ThesisId, Version]]:
        found: set[tuple[ThesisId, Version]] = set()
        for path in self._folder.glob(f"*/*{_SUFFIX}"):
            match = _NAME.fullmatch(path.name)
            if match is not None:
                found.add((ThesisId(unquote(match["id"])), Version(int(match["version"]))))
        return found

    def remove_partial_files(self) -> int:
        """Delete the temporary files that a killed run left behind and return how many."""
        partial = list(self._folder.glob(f"*/*{_PARTIAL}"))
        for path in partial:
            path.unlink(missing_ok=True)
        return len(partial)
