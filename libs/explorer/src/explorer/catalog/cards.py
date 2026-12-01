"""The card of a thesis: the fields that a result shows, from a record and from the catalog.

`build_card` reads them from the metadata of a record, synchronization stores them with
every version, and `find_cards` reads them from the current version in the catalog. The
link to DSpace is not among them: the address of DSpace is in the configuration of
`explorer.harvest`, which the catalog does not import.
"""

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass

from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from explorer.db.connection import borrow_connection, passing_failures
from explorer.domain import ThesisId, ThesisRecord, shorten_language


@dataclass(frozen=True, slots=True)
class Card:
    """The fields that a result shows, besides the link to DSpace."""

    title: str
    title_language: str | None
    authors: tuple[str, ...]
    year: int | None
    faculty: str | None
    thesis_type: str | None
    defence_status: str | None


def build_card(record: ThesisRecord) -> Card:
    """Return the fields of a result from the metadata of a record."""
    title = next((item for item in record.metadata if item.field == "dc.title"), None)
    issued = record.first("dc.date.issued") or ""
    faculty = (
        record.first("uk.faculty-name.cs")
        or _find_in_language(record, "dc.description.faculty", "cs")
        or record.first("dc.description.faculty")
    )
    return Card(
        title=title.value if title else "",
        title_language=shorten_language(title.language) if title else None,
        authors=tuple(item.value for item in record.metadata if item.field == "dc.creator"),
        year=int(issued[:4]) if issued[:4].isdigit() else None,
        faculty=faculty,
        thesis_type=record.first("dc.type"),
        defence_status=record.first("uk.thesis.defenceStatus"),
    )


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


type CardLookup = Callable[[Collection[ThesisId]], Mapping[ThesisId, Card]]
"""Returns the card of the current version of each thesis id it gets.

A thesis that the catalog does not know is missing from the result.
"""


def build_card_lookup(pool: ConnectionPool[Connection[TupleRow]]) -> CardLookup:
    """Return a `CardLookup` that calls `find_cards` with a connection of `pool` per call.

    Each call borrows a connection, so threads of the API can read cards at once. The lookup
    raises what `borrow_connection` raises, such as `Unavailable` for a lost connection or
    a pool without a free connection in time.
    """

    def look_up(thesis_ids: Collection[ThesisId]) -> Mapping[ThesisId, Card]:
        with borrow_connection(pool, "cannot read the cards of theses") as connection:
            return find_cards(connection, thesis_ids)

    return look_up


def _find_in_language(record: ThesisRecord, field: str, language: str) -> str | None:
    return next(
        (
            item.value
            for item in record.metadata
            if item.field == field and shorten_language(item.language) == language
        ),
        None,
    )
