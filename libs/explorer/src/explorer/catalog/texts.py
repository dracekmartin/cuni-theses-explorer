"""What the chunker and the extractor take from the catalog: bodies and metadata of versions.

`list_body_texts` names the bodies of the current public versions, `list_metadata_versions`
the current versions whose metadata DSpace shows, and `read_version_metadata` reads the
metadata of one version.
"""

from collections.abc import Collection
from typing import LiteralString

from psycopg import Connection
from psycopg.rows import TupleRow

from explorer.catalog.sync import find_latest_snapshot
from explorer.catalog.versions import decode_files, decode_metadata
from explorer.db.connection import passing_failures
from explorer.domain import (
    AccessStatus,
    BodyText,
    MetadataValue,
    ThesisId,
    Version,
    VersionKey,
    find_body_file,
)


def list_body_texts(
    connection: Connection[TupleRow], scope: Collection[ThesisId] | None = None
) -> list[BodyText] | None:
    """Return the text files of the bodies of the current versions that DSpace publishes now.

    The list leaves out a withdrawn thesis, a locked text, a version without a text file of
    the body and the theses outside `scope`. It is sorted by thesis.

    The function returns None in two cases, so that a caller that deletes what the list does
    not name deletes nothing. Before the first snapshot, which synchronization writes when
    a harvest finishes, the catalog may hold only some of the theses. An empty list more
    likely comes from a fault, such as a full harvest in which DSpace refused every page,
    than from a scope without a public thesis.
    """
    found = _select_current(
        connection,
        "SELECT t.id, t.current_version, v.files FROM catalog.theses t"
        " JOIN catalog.versions v ON v.thesis_id = t.id AND v.version = t.current_version"
        " WHERE t.status = %s",
        AccessStatus.PUBLIC,
        scope,
        "cannot read the texts of the catalog",
    )
    texts: list[BodyText] = []
    for thesis_id, version, files in found or []:
        body = find_body_file(decode_files(files))
        if body is not None:
            texts.append(
                BodyText(ThesisId(thesis_id), Version(version), body.url, body.size, body.md5)
            )
    return texts or None


def list_metadata_versions(
    connection: Connection[TupleRow], scope: Collection[ThesisId] | None = None
) -> list[VersionKey] | None:
    """Return the current versions of the theses that DSpace shows now, sorted by thesis.

    A thesis with a locked text keeps its metadata public, so the list leaves out only
    a withdrawn thesis and the theses outside `scope`. The function returns None for the
    same two reasons as `list_body_texts`: before the first snapshot and instead of an empty
    list.
    """
    found = _select_current(
        connection,
        "SELECT t.id, t.current_version FROM catalog.theses t WHERE t.status <> %s",
        AccessStatus.WITHDRAWN,
        scope,
        "cannot read the versions of the catalog",
    )
    return [(ThesisId(thesis_id), Version(version)) for thesis_id, version in found or []] or None


def read_version_metadata(
    connection: Connection[TupleRow], thesis_id: ThesisId, version: Version
) -> tuple[MetadataValue, ...] | None:
    """Return the metadata of a thesis version, or None when the catalog does not hold it."""
    with passing_failures(connection, "cannot read the metadata of a version"):
        row = connection.execute(
            "SELECT metadata FROM catalog.versions WHERE thesis_id = %s AND version = %s",
            (thesis_id, version),
        ).fetchone()
    return None if row is None else decode_metadata(row[0])


def _select_current(
    connection: Connection[TupleRow],
    query: LiteralString,
    status: AccessStatus,
    scope: Collection[ThesisId] | None,
    what: str,
) -> list[TupleRow] | None:
    with passing_failures(connection, what):
        if find_latest_snapshot(connection) is None:
            return None
        if scope is None:
            rows = connection.execute(query + " ORDER BY t.id", (status,))
        else:
            rows = connection.execute(
                query + " AND t.id = ANY(%s) ORDER BY t.id", (status, list(scope))
            )
        return rows.fetchall()
