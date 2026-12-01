"""The access status of a thesis: computed from the fields of a record, read from the catalog."""

from collections.abc import Collection

from psycopg import Connection
from psycopg.rows import TupleRow

from explorer.db.connection import passing_failures
from explorer.domain import (
    AccessStatus,
    ThesisAccess,
    ThesisId,
    ThesisRecord,
    Version,
    find_body_file,
)

# The fields of the metadata that change with access. `hash_content` leaves them out, so
# a change in them makes no new version.
ACCESS_FIELDS = frozenset({"uk.file-availability", "uk.embargo.reason", "dc.date.embargoEndDate"})
_OPEN = "open access"
# `uk.file-availability`: V means public, P public with some annexes locked, VUK for
# members of the university only, N not at all.
_PUBLIC_AVAILABILITY = frozenset({"V", "P"})


def access_status(record: ThesisRecord) -> AccessStatus:
    """Return whether DSpace publishes the text of a record or only its metadata.

    The text is public when `uk.file-availability` is missing, V or P, and the access of the
    body file, or else of the record, is missing or `open access`.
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


def read_access_fields(record: ThesisRecord) -> dict[str, object]:
    """Return the fields of a record about its access, as the catalog stores them in JSON.

    For example `{"drm": "open access", "file_availability": "V", "embargo_reason": null,
    "embargo_end": null, "files": {"2": "open access"}}`, where `files` maps the sequence
    number of a file to its own access and leaves out a file without one.
    """
    return {
        "drm": record.access,
        "file_availability": record.first("uk.file-availability"),
        "embargo_reason": record.first("uk.embargo.reason"),
        "embargo_end": record.first("dc.date.embargoEndDate"),
        "files": {str(file.sequence): file.access for file in record.files if file.access},
    }


def current_access(
    connection: Connection[TupleRow], thesis_ids: Collection[ThesisId]
) -> dict[ThesisId, ThesisAccess]:
    """Return the current version and the access status of each of the theses in the catalog.

    A thesis that the catalog does not know is missing from the result, so a caller that
    shows only public theses drops it.
    """
    with passing_failures(connection, "cannot read the access of theses"):
        rows = connection.execute(
            "SELECT id, current_version, status FROM catalog.theses WHERE id = ANY(%s)",
            (list(thesis_ids),),
        ).fetchall()
    return {
        ThesisId(thesis_id): ThesisAccess(Version(version), AccessStatus(status))
        for thesis_id, version, status in rows
    }
