"""The fields that a result shows of a thesis, read from its current version in the catalog.

`build_card` in `explorer.catalog.sync` reads them from a record, and synchronization stores
them with every version. The link to DSpace is not among them: the address of DSpace is
in the configuration of `explorer.harvest`, which the catalog does not import.
"""

from collections.abc import Collection

from psycopg import Connection
from psycopg.rows import TupleRow

from explorer.catalog.sync import Card
from explorer.db.connection import passing_failures
from explorer.domain import ThesisId


def find_cards(
    connection: Connection[TupleRow], thesis_ids: Collection[ThesisId]
) -> dict[ThesisId, Card]:
    """Return the `Card` of the current version of each thesis in `thesis_ids`.

    A thesis that the catalog does not know is missing from the result. The query does not
    filter by the access status, so a withdrawn thesis has a card too.
    """
    with passing_failures(connection, "cannot read the cards of theses"):
        rows = connection.execute(
            "SELECT v.thesis_id, v.title, v.title_language, v.authors, v.year, v.faculty,"
            " v.thesis_type, v.defence_status"
            " FROM catalog.theses t JOIN catalog.versions v"
            " ON v.thesis_id = t.id AND v.version = t.current_version"
            " WHERE t.id = ANY(%s)",
            (list(thesis_ids),),
        ).fetchall()
    return {
        ThesisId(thesis_id): Card(
            title=title,
            title_language=title_language,
            authors=tuple(authors),
            year=year,
            faculty=faculty,
            thesis_type=thesis_type,
            defence_status=defence_status,
        )
        for (
            thesis_id,
            title,
            title_language,
            authors,
            year,
            faculty,
            thesis_type,
            defence_status,
        ) in rows
    }
