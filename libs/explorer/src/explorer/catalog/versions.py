"""The content of a thesis version in the catalog: when it changes and how its files are stored.

The catalog keeps a content hash for each version. `synchronize` computes the hash of each
record that is newer than the stored one: a different hash makes a new version, the same
hash keeps the current one. The hash leaves out what decides access, so a text that gets
locked or released keeps its version and only its access changes. The files of a version
are stored as JSON in `catalog.versions.files`: `encode_files` returns the objects to store
and `decode_files` turns them back into files.
"""

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import fields

from explorer.catalog.access import ACCESS_FIELDS
from explorer.domain import ThesisFile, ThesisRecord

# The attributes of a file that belong to the content of a version, in the order of
# `ThesisFile`. The access of a file is left out, because the catalog keeps it with the
# fields of access (`read_access_fields`) and a change of access makes no new version.
# The hash takes the values in this order, so a new or moved field of `ThesisFile` changes
# the hash of every record.
_FILE_ATTRIBUTES = tuple(field.name for field in fields(ThesisFile) if field.name != "access")


def hash_content(record: ThesisRecord) -> str:
    """Return a hash of the metadata and the files of a record, without the fields of access.

    The order of the values does not count, because DSpace may save them in another order.
    """
    metadata = [
        _to_json([item.field, item.value, item.language])
        for item in record.metadata
        if item.field not in ACCESS_FIELDS
    ]
    files = [_to_json([getattr(file, name) for name in _FILE_ATTRIBUTES]) for file in record.files]
    # Sorted as text, because None and a string cannot be compared.
    canonical = _to_json([sorted(metadata), sorted(files)])
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def encode_files(files: Iterable[ThesisFile]) -> list[dict[str, object]]:
    """Return the files of a version as objects for `catalog.versions.files`, without access.

    For example, a file becomes `{"bundle": "TEXT", "sequence": 2, "name": "work.pdf.txt",
    "description": null, "format": "text/plain", "size": 4096, "url": "https://…",
    "md5": "…"}` in the JSON.
    """
    return [{name: getattr(file, name) for name in _FILE_ATTRIBUTES} for file in files]


def decode_files(items: Iterable[Mapping[str, object]]) -> list[ThesisFile]:
    """Return the files from the objects of `encode_files`, each with None as its access."""
    return [
        ThesisFile(
            bundle=str(item["bundle"]),
            sequence=int(str(item["sequence"])),
            name=str(item["name"]),
            description=None if item["description"] is None else str(item["description"]),
            format=None if item["format"] is None else str(item["format"]),
            size=int(str(item["size"])),
            url=str(item["url"]),
            md5=None if item["md5"] is None else str(item["md5"]),
            access=None,
        )
        for item in items
    ]


def _to_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
