"""The catalog of the whole university for evaluation version v3, read from its database.

v3 takes its theses from the deployment config/deployment/full.toml, the catalog that the
index of the whole university is built from, so that the corpus of v3 is what the search
holds. An entry has the shape of a line of data/04-full-harvest/catalog.jsonl.gz, which the
scripts of v1 and v2 read, so `groups.member` and `build_v1_corpus.to_thesis` take it as it
is. The fields map from the metadata as in experiments/04-full-harvest/xoai.py.

The password of the database comes from EXPLORER_DATABASE_PASSWORD.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from common import REPO_ROOT, short_lang

from explorer.catalog.versions import decode_files
from explorer.db.connection import connect
from explorer.deployment import Deployment, load_deployment
from explorer.domain import ThesisId, Version, find_body_file
from explorer.texts.storage import TextStorage

DEPLOYMENT = REPO_ROOT / "config" / "deployment" / "full.toml"
PUBLIC = "public"
QUERY = (
    "SELECT t.id, t.current_version, t.status, v.defence_status, v.metadata, v.files"
    " FROM catalog.theses t"
    " JOIN catalog.versions v ON v.thesis_id = t.id AND v.version = t.current_version"
)

# A field and its values with their languages, in the order of DSpace.
Fields = dict[str, list[list[str | None]]]


def load_full_deployment() -> Deployment:
    return load_deployment(DEPLOYMENT, os.environ)


def read_fields(metadata: Iterable[list[str | None]]) -> Fields:
    """The fields of a version as experiment 04 stored them, from the catalog's list of
    [field, value, language]."""
    fields: Fields = {}
    for name, value, language in metadata:
        if name is not None:
            fields.setdefault(name, []).append([value, language])
    return fields


def _first(fields: Fields, key: str) -> str | None:
    values = fields.get(key, [])
    return values[0][0] if values else None


def _in_language(fields: Fields, key: str, lang: str) -> str | None:
    for value, language in fields.get(key, []):
        if short_lang(language) == lang:
            return value
    return None


def _keywords(fields: Fields, lang: str) -> list[str]:
    """Keywords of one language. DSpace stores them as one value separated by '|'."""
    keywords: list[str] = []
    for value, language in fields.get("dc.subject", []):
        if value and short_lang(language) == lang:
            keywords.extend(part.strip() for part in value.split("|") if part.strip())
    return keywords


def thesis_fields(fields: Fields) -> dict[str, Any]:
    """The fields of the Thesis record of experiment 02."""
    titles = fields.get("dc.title", [])
    translated = fields.get("dc.title.translated", [])
    return {
        "faculty": _first(fields, "uk.faculty-name.cs")
        or _in_language(fields, "dc.description.faculty", "cs")
        or _first(fields, "dc.description.faculty"),
        "department": _in_language(fields, "dc.description.department", "cs")
        or _first(fields, "dc.description.department"),
        "thesis_type": _first(fields, "dc.type"),
        "year": _first(fields, "dc.date.issued"),
        "language": short_lang(_first(fields, "dc.language.iso")),
        "title": (titles[0][0] or "") if titles else "",
        "title_lang": short_lang(titles[0][1]) if titles else None,
        "title_translated": translated[0][0] if translated else None,
        "title_translated_lang": short_lang(translated[0][1]) if translated else None,
        "abstract_cs": _first(fields, "uk.abstract.cs")
        or _in_language(fields, "dc.description.abstract", "cs"),
        "abstract_en": _first(fields, "uk.abstract.en")
        or _in_language(fields, "dc.description.abstract", "en"),
        "keywords_cs": _keywords(fields, "cs"),
        "keywords_en": _keywords(fields, "en"),
    }


def build_entry(
    handle: str,
    version: int,
    status: str,
    defence_status: str | None,
    metadata: list[list[str | None]],
    files: list[dict[str, Any]],
) -> dict[str, Any]:
    """One thesis of the catalog in the shape of experiment 04. `body` is the text file of
    the body that `extract` downloads, None without one."""
    fields = read_fields(metadata)
    body = find_body_file(decode_files(files))
    return {
        "handle": handle,
        "version": version,
        "status": status,
        "fields": fields,
        **thesis_fields(fields),
        "defence_status": defence_status,
        "body": None if body is None else {"url": body.url, "size": body.size},
    }


def iter_catalog(
    deployment: Deployment, handles: Iterable[str] | None = None
) -> Iterator[dict[str, Any]]:
    """Every thesis of the catalog, or those of `handles`, ordered by handle.

    A server-side cursor streams the rows, so that the metadata of all theses, abstracts
    included, are never in memory at once.
    """
    password = deployment.secrets.database_password
    with (
        connect(deployment.config.database, password) as connection,
        connection.transaction(),
    ):
        cursor = connection.cursor(name="catalog_v3")
        if handles is None:
            cursor.execute(QUERY + " ORDER BY t.id")
        else:
            cursor.execute(QUERY + " WHERE t.id = ANY(%s) ORDER BY t.id", (sorted(handles),))
        for row in cursor:
            yield build_entry(*row)


def read_text(deployment: Deployment, entry: dict[str, Any]) -> str | None:
    """The body text that `extract` stored for the current version, None while it is missing."""
    storage = TextStorage(deployment.require_files())
    return storage.read(ThesisId(entry["handle"]), Version(entry["version"]))


def text_path(deployment: Deployment, entry: dict[str, Any]) -> Path:
    """The gzip file where `extract` stores the text of the current version, which may not
    exist yet."""
    storage = TextStorage(deployment.require_files())
    return storage.path_of(ThesisId(entry["handle"]), Version(entry["version"]))


def is_public(entry: dict[str, Any]) -> bool:
    """Whether the index of the whole university can hold the thesis: DSpace publishes it
    and it has a text file of the body."""
    return entry["status"] == PUBLIC and entry["body"] is not None
