"""What DSpace publishes of a thesis: from the fields of a record, and now in the catalog."""

from collections.abc import Collection

from psycopg import Connection
from psycopg.rows import TupleRow

from explorer.catalog.fields import find_body_file
from explorer.db.connection import passing_failures
from explorer.domain import AccessStatus, ThesisAccess, ThesisId, ThesisRecord, Version

_OPEN = "open access"
# `uk.file-availability`: V means public, P public with some annexes locked, VUK for
# members of the university only, N not at all.
_PUBLIC_AVAILABILITY = frozenset({"V", "P"})


def access_status(record: ThesisRecord) -> AccessStatus:
    """Return whether DSpace publishes the text of a record or only its metadata.

    A value of availability that the catalog does not know locks the text, so a new kind of
    restriction in DSpace does not publish anything.
    """
    availability = record.first("uk.file-availability")
    if availability is not None and availability not in _PUBLIC_AVAILABILITY:
        return AccessStatus.TEXT_LOCKED
    body = find_body_file(record.files)
    access = (body.access if body else None) or record.access
    if access not in (None, _OPEN):
        return AccessStatus.TEXT_LOCKED
    return AccessStatus.PUBLIC


def current_access(
    connection: Connection[TupleRow], thesis_ids: Collection[ThesisId]
) -> dict[ThesisId, ThesisAccess]:
    """Return the current version and the access status of each of the theses in the catalog.

    A thesis that the catalog does not know is missing from the result, so a caller that
    shows only public theses drops it.
    """
    with passing_failures(connection, "cannot read the access of theses"):
        rows = connection.execute(
            "SELECT id, current_version,"
            " CASE WHEN withdrawn IS NULL THEN access ELSE %s END"
            " FROM catalog.theses WHERE id = ANY(%s)",
            (AccessStatus.WITHDRAWN, list(thesis_ids)),
        ).fetchall()
    return {
        ThesisId(thesis_id): ThesisAccess(Version(version), AccessStatus(status))
        for thesis_id, version, status in rows
    }
