"""The content of a thesis version in the catalog: when it changes and how it is stored.

The catalog keeps a content hash for each version. `synchronize` computes the hash of each
record that is newer than the stored one: a different hash makes a new version, the same
hash keeps the current one. The hash leaves out what decides access, so a text that gets
locked or released keeps its version and only its access changes. The metadata and the
files of a version are stored as JSON in `catalog.versions.metadata` and
`catalog.versions.files`: `encode_metadata` and `encode_files` return the values to store,
`decode_metadata` and `decode_files` turn them back. A value is stored with characters in
place of HTML entities (`unescape_metadata`).
"""

import hashlib
import html
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import fields

from explorer.catalog.access import ACCESS_FIELDS
from explorer.domain import MetadataValue, ThesisFile, ThesisRecord

# The attributes of a file that belong to the content of a version, in the order of
# `ThesisFile`. The access of a file is left out, because the catalog keeps it with the
# fields of access (`read_access_fields`) and a change of access makes no new version.
# The hash takes the values in this order, so a new or moved field of `ThesisFile` changes
# the hash of every record.
_FILE_ATTRIBUTES = tuple(field.name for field in fields(ThesisFile) if field.name != "access")

# A name counts as an entity only with its semicolon, a number with or without one.
# `html.unescape` alone also decodes a name without a semicolon inside a word, and on
# 2026-12-14 it turned "sport&regeneration" in an abstract of DSpace UK into
# "sport®eneration".
_ENTITY = re.compile(r"&(?:#[0-9]+;?|#[xX][0-9a-fA-F]+;?|[A-Za-z][A-Za-z0-9]*;)")
# DSpace UK splits keywords at semicolons, also at the one that ends an entity, so on
# 2026-12-14, 145 keywords ended with an entity without its semicolon, such as `&apos`.
# The values held no entity names other than these five, and another name at the end of
# a value is text, such as "R&D".
_CUT_ENTITY = re.compile(r"&(?:amp|apos|gt|lt|quot)$")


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


def unescape_metadata(metadata: Iterable[MetadataValue]) -> tuple[MetadataValue, ...]:
    """Return the metadata with characters in place of HTML entities, such as `"` for `&quot;`.

    DSpace UK keeps HTML entities in the values. On 2026-12-14, 4,957 of about 169,000
    theses had them in nine fields, mostly in titles, abstracts and keywords. 72 values were
    escaped twice, such as `&amp;amp;`, so a value is unescaped until it stops changing.
    Unescaping the result again changes nothing, so a stored value can be unescaped any
    number of times without changing its content hash. A name without its semicolon stays
    text, such as `&region` in `?id=5&region=cz`, except `&amp`, `&apos`, `&gt`, `&lt` and
    `&quot` at the end of a value, where a keyword was cut at the semicolon.
    """
    return tuple(
        MetadataValue(item.field, _unescape(item.value), item.language) for item in metadata
    )


def encode_metadata(metadata: Iterable[MetadataValue]) -> list[list[str | None]]:
    """Return the metadata of a version as lists for `catalog.versions.metadata`.

    Each value becomes its field, its value and its language, for example
    `["dc.title", "Název práce", "cs_CZ"]` in the JSON, with null for a value without
    a language.
    """
    return [[item.field, item.value, item.language] for item in metadata]


def decode_metadata(items: Iterable[Sequence[str | None]]) -> tuple[MetadataValue, ...]:
    """Return the metadata from the lists of `encode_metadata`, in their order."""
    return tuple(
        MetadataValue(field=str(field), value=str(value), language=language)
        for field, value, language in items
    )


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


def _unescape(value: str) -> str:
    while (unescaped := _unescape_once(value)) != value:
        value = unescaped
    return value


def _unescape_once(value: str) -> str:
    value = _ENTITY.sub(lambda match: html.unescape(match.group()), value)
    return _CUT_ENTITY.sub(lambda match: html.unescape(f"{match.group()};"), value)


def _to_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
