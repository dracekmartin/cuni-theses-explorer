"""The texts that the catalog asks for: the bodies of the current public versions."""

from collections.abc import Collection

from psycopg import Connection
from psycopg.rows import TupleRow

from explorer.catalog.fields import find_body_file
from explorer.db.connection import passing_failures
from explorer.domain import AccessStatus, BodyText, ThesisFile, ThesisId, Version


def list_body_texts(
    connection: Connection[TupleRow], scope: Collection[ThesisId] | None = None
) -> list[BodyText]:
    """Return the text files of the bodies of the current versions that DSpace publishes now.

    The list leaves out a withdrawn thesis, a locked text, a version without a text file of
    the body and the theses outside `scope`. It is sorted by thesis.
    """
    query = (
        "SELECT t.id, t.current_version, v.files FROM catalog.theses t"
        " JOIN catalog.versions v ON v.thesis_id = t.id AND v.version = t.current_version"
        " WHERE t.withdrawn IS NULL AND t.access = %s"
    )
    with passing_failures(connection, "cannot read the texts of the catalog"):
        if scope is None:
            rows = connection.execute(query + " ORDER BY t.id", (AccessStatus.PUBLIC,))
        else:
            rows = connection.execute(
                query + " AND t.id = ANY(%s) ORDER BY t.id", (AccessStatus.PUBLIC, list(scope))
            )
        found = rows.fetchall()
    texts: list[BodyText] = []
    for thesis_id, version, files in found:
        body = find_body_file(_to_thesis_file(item) for item in files)
        if body is not None:
            texts.append(
                BodyText(ThesisId(thesis_id), Version(version), body.url, body.size, body.md5)
            )
    return texts


def _to_thesis_file(item: dict[str, object]) -> ThesisFile:
    # The catalog keeps the access of files apart, the body needs only the rest.
    return ThesisFile(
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
