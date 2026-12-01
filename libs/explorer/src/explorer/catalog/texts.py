"""The texts that the catalog asks for: the bodies of the current public versions."""

from collections.abc import Collection

from psycopg import Connection
from psycopg.rows import TupleRow

from explorer.catalog.sync import find_latest_snapshot
from explorer.catalog.versions import decode_files
from explorer.db.connection import passing_failures
from explorer.domain import AccessStatus, BodyText, ThesisId, Version, find_body_file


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
    query = (
        "SELECT t.id, t.current_version, v.files FROM catalog.theses t"
        " JOIN catalog.versions v ON v.thesis_id = t.id AND v.version = t.current_version"
        " WHERE t.status = %s"
    )
    with passing_failures(connection, "cannot read the texts of the catalog"):
        if find_latest_snapshot(connection) is None:
            return None
        if scope is None:
            rows = connection.execute(query + " ORDER BY t.id", (AccessStatus.PUBLIC,))
        else:
            rows = connection.execute(
                query + " AND t.id = ANY(%s) ORDER BY t.id", (AccessStatus.PUBLIC, list(scope))
            )
        found = rows.fetchall()
    texts: list[BodyText] = []
    for thesis_id, version, files in found:
        body = find_body_file(decode_files(files))
        if body is not None:
            texts.append(
                BodyText(ThesisId(thesis_id), Version(version), body.url, body.size, body.md5)
            )
    return texts or None
