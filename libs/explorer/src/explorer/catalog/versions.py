"""The rule for when a change of a DSpace record gives a thesis a new version in the catalog.

The catalog keeps a content hash for each version. `synchronize` computes the hash of each
record that is newer than the stored one: a different hash makes a new version, the same
hash keeps the current one. The hash leaves out what decides access, so a text that gets
locked or released keeps its version and only its access changes.
"""

import hashlib
import json

from explorer.catalog.access import ACCESS_FIELDS
from explorer.domain import ThesisRecord


def hash_content(record: ThesisRecord) -> str:
    """Return a hash of the metadata and the files of a record, without the fields of access.

    The order of the values does not count, because DSpace may save them in another order.
    """
    metadata = [
        _to_json([item.field, item.value, item.language])
        for item in record.metadata
        if item.field not in ACCESS_FIELDS
    ]
    files = [
        _to_json(
            [
                file.bundle,
                file.sequence,
                file.name,
                file.description,
                file.format,
                file.size,
                file.url,
                file.md5,
            ]
        )
        for file in record.files
    ]
    # Sorted as text, because None and a string cannot be compared.
    canonical = _to_json([sorted(metadata), sorted(files)])
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _to_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
