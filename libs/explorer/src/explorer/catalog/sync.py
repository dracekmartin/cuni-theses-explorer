"""Synchronization of the catalog with DSpace: changed records, withdrawals and snapshots.

A harvest covers the records changed since a time, or every record in a full harvest.
Each page of records goes into one transaction together with the position of its
set, so a run that stops or dies continues with the next page. A full harvest then
withdraws the theses that OAI no longer lists. It also checks the pages of the theses in
scope, because a removed thesis can stay in OAI while its page answers 404.
"""

import logging
from collections import Counter
from collections.abc import Callable, Collection
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb

from explorer.catalog.access import access_status, read_access_fields
from explorer.catalog.runs import Run
from explorer.catalog.versions import hash_content
from explorer.db.connection import passing_failures
from explorer.domain import AccessStatus, RecordPage, ThesisId, ThesisRecord, shorten_language

_logger = logging.getLogger(__name__)
_DELETED = "deleted"
_NOT_LISTED = "not listed"
_PAGE_GONE = "page gone"


class RecordSource(Protocol):
    """What synchronization reads from DSpace, as the client in `explorer.harvest.dspace` does."""

    def fetch_server_time(self) -> datetime:
        """Return the time of DSpace, where the next harvest of changes starts."""
        ...

    def fetch_thesis_sets(self) -> tuple[str, ...]:
        """Return the sets that hold theses."""
        ...

    def fetch_records(self, set_spec: str, since: datetime | None, token: str | None) -> RecordPage:
        """Return the page of a set that the token names, or its first page without one."""
        ...

    def page_exists(self, thesis_id: ThesisId) -> bool | None:
        """Return whether DSpace shows the page of a thesis, None when it cannot tell."""
        ...


@dataclass(frozen=True, slots=True)
class _Harvest:
    id: int
    full: bool
    since: datetime | None


def synchronize(
    connection: Connection[TupleRow],
    source: RecordSource,
    run: Run,
    stopping: Callable[[], bool],
    counts: Counter[str],
    *,
    full: bool = False,
    since: datetime | None = None,
    scope: Collection[ThesisId] | None = None,
) -> bool:
    """Bring the catalog in step with DSpace. Return False when `stopping` ended the run early.

    The run continues an unfinished harvest unless `since` asks for a new start or `full`
    for a full harvest. Without `since`, a new harvest starts where the last finished one
    ended, and the first one reads everything. A full harvest checks the pages of the
    theses in `scope`, or of every thesis without it. `counts` grows with what the run did.
    """
    if full and since is not None:
        raise ValueError("a full harvest reads every record, it takes no since")
    with passing_failures(connection, "synchronization lost the database"):
        harvest = _start_or_continue_harvest(connection, source, run, full=full, since=since)
        for position in _find_unfinished_sets(connection, harvest):
            if not _read_set(connection, source, run, stopping, counts, harvest, position):
                return False
        if harvest.full:
            _withdraw_unlisted(connection, harvest, counts)
            if not _check_pages(connection, source, stopping, counts, harvest, scope):
                return False
        _finish_harvest(connection, harvest, run)
    return True


def _start_or_continue_harvest(
    connection: Connection[TupleRow],
    source: RecordSource,
    run: Run,
    *,
    full: bool,
    since: datetime | None,
) -> _Harvest:
    row = connection.execute(
        "SELECT id, kind, since FROM catalog.harvests"
        " WHERE finished_run IS NULL AND NOT abandoned ORDER BY id DESC LIMIT 1"
    ).fetchone()
    unfinished = None if row is None else _Harvest(row[0], row[1] == "full", row[2])
    # A full harvest covers a harvest of changes too, so it never gives way to one.
    if unfinished is not None and since is None and (unfinished.full or not full):
        _logger.info("continuing harvest %d", unfinished.id)
        return unfinished
    until = source.fetch_server_time()
    if not full and since is None:
        last = connection.execute(
            "SELECT until FROM catalog.harvests WHERE finished_run IS NOT NULL"
            " ORDER BY id DESC LIMIT 1"
        ).fetchone()
        since = None if last is None else last[0]
    sets = source.fetch_thesis_sets()
    with connection.transaction():
        if unfinished is not None:
            connection.execute(
                "UPDATE catalog.harvests SET abandoned = true WHERE id = %s", (unfinished.id,)
            )
            _logger.info("harvest %d gives way to a new one", unfinished.id)
        inserted = connection.execute(
            "INSERT INTO catalog.harvests (kind, since, until, started_run)"
            " VALUES (%s, %s, %s, %s) RETURNING id",
            ("full" if full else "changes", since, until, run.id),
        ).fetchone()
        if inserted is None:
            raise AssertionError("INSERT ... RETURNING returned no row")
        with connection.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO catalog.harvest_sets (harvest_id, set_spec) VALUES (%s, %s)",
                [(inserted[0], spec) for spec in sets],
            )
    _logger.info("harvest %d of %d sets, full: %s", inserted[0], len(sets), full)
    return _Harvest(inserted[0], full, since)


@dataclass(frozen=True, slots=True)
class _Position:
    set_spec: str
    token: str | None
    size: int | None


def _find_unfinished_sets(connection: Connection[TupleRow], harvest: _Harvest) -> list[_Position]:
    rows = connection.execute(
        "SELECT set_spec, token, size FROM catalog.harvest_sets"
        " WHERE harvest_id = %s AND NOT finished ORDER BY set_spec",
        (harvest.id,),
    ).fetchall()
    return [_Position(*row) for row in rows]


def _read_set(
    connection: Connection[TupleRow],
    source: RecordSource,
    run: Run,
    stopping: Callable[[], bool],
    counts: Counter[str],
    harvest: _Harvest,
    position: _Position,
) -> bool:
    set_spec, token, size = position.set_spec, position.token, position.size
    while not stopping():
        page = source.fetch_records(set_spec, harvest.since, token)
        # A token holds an offset, so a list that lost records skips as many after it.
        if token is not None and size is not None and page.size is not None and page.size < size:
            _logger.warning(
                "set %s shrank from %d records to %d, reading it again", set_spec, size, page.size
            )
            page = source.fetch_records(set_spec, harvest.since, None)
            counts["sets_read_again"] += 1
        size = page.size if page.size is not None else size
        saved: Counter[str] = Counter()
        with connection.transaction():
            for record in page.records:
                _save_record(connection, harvest, run, record, saved)
            connection.execute(
                "UPDATE catalog.harvest_sets SET token = %s, size = %s, finished = %s"
                " WHERE harvest_id = %s AND set_spec = %s",
                (page.token, size, page.token is None, harvest.id, set_spec),
            )
        # Counted after the commit, so a failed page counts nothing.
        counts.update(saved)
        counts["pages"] += 1
        counts["records"] += len(page.records)
        if page.token is None:
            _logger.info("set %s read", set_spec)
            return True
        token = page.token
    return False


def _save_record(
    connection: Connection[TupleRow],
    harvest: _Harvest,
    run: Run,
    record: ThesisRecord,
    counts: Counter[str],
) -> None:
    listed = harvest.id if harvest.full else None
    row = connection.execute(
        "SELECT t.current_version, t.datestamp, v.content_hash, t.access, t.withdrawn"
        " FROM catalog.theses t"
        " JOIN catalog.versions v ON v.thesis_id = t.id AND v.version = t.current_version"
        " WHERE t.id = %s",
        (record.thesis_id,),
    ).fetchone()
    if row is None:
        if not record.deleted:
            _insert_thesis(connection, record, run, listed)
            counts["new_theses"] += 1
        return
    version, datestamp, stored_hash, stored_access, withdrawn = row
    if record.deleted:
        if withdrawn is None:
            counts["withdrawn"] += 1
        connection.execute(
            "UPDATE catalog.theses SET withdrawn = COALESCE(withdrawn, %s),"
            " listed_in = COALESCE(%s, listed_in) WHERE id = %s",
            (_DELETED, listed, record.thesis_id),
        )
        return
    # DSpace UK lists a few theses twice, once with an older stale record.
    if record.datestamp < datestamp:
        counts["stale_records"] += 1
        connection.execute(
            "UPDATE catalog.theses SET listed_in = COALESCE(%s, listed_in) WHERE id = %s",
            (listed, record.thesis_id),
        )
        return
    if hash_content(record) != stored_hash:
        version += 1
        _insert_version(connection, record, version, run)
        counts["new_versions"] += 1
    access = access_status(record)
    if access != stored_access:
        counts["access_changes"] += 1
    if withdrawn in (_DELETED, _NOT_LISTED):
        counts["restored"] += 1
    connection.execute(
        "UPDATE catalog.theses SET current_version = %s, datestamp = %s, collection = %s,"
        " access = %s, access_fields = %s, listed_in = COALESCE(%s, listed_in),"
        # Only the page decides about a thesis whose page is gone.
        " withdrawn = CASE WHEN withdrawn = %s THEN withdrawn END"
        " WHERE id = %s",
        (
            version,
            record.datestamp,
            record.collection,
            access,
            Jsonb(read_access_fields(record)),
            listed,
            _PAGE_GONE,
            record.thesis_id,
        ),
    )


def _insert_thesis(
    connection: Connection[TupleRow], record: ThesisRecord, run: Run, listed: int | None
) -> None:
    connection.execute(
        "INSERT INTO catalog.theses"
        " (id, current_version, datestamp, collection, access, access_fields, listed_in)"
        " VALUES (%s, 1, %s, %s, %s, %s, %s)",
        (
            record.thesis_id,
            record.datestamp,
            record.collection,
            access_status(record),
            Jsonb(read_access_fields(record)),
            listed,
        ),
    )
    _insert_version(connection, record, 1, run)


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


def _find_in_language(record: ThesisRecord, field: str, language: str) -> str | None:
    return next(
        (
            item.value
            for item in record.metadata
            if item.field == field and shorten_language(item.language) == language
        ),
        None,
    )


def _insert_version(
    connection: Connection[TupleRow], record: ThesisRecord, version: int, run: Run
) -> None:
    fields = build_card(record)
    connection.execute(
        "INSERT INTO catalog.versions (thesis_id, version, content_hash, datestamp, run_id,"
        " title, title_language, authors, year, faculty, thesis_type, defence_status,"
        " metadata, files)"
        " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
        (
            record.thesis_id,
            version,
            hash_content(record),
            record.datestamp,
            run.id,
            fields.title,
            fields.title_language,
            list(fields.authors),
            fields.year,
            fields.faculty,
            fields.thesis_type,
            fields.defence_status,
            Jsonb([[item.field, item.value, item.language] for item in record.metadata]),
            Jsonb(
                [
                    {
                        "bundle": file.bundle,
                        "sequence": file.sequence,
                        "name": file.name,
                        "description": file.description,
                        "format": file.format,
                        "size": file.size,
                        "url": file.url,
                        "md5": file.md5,
                    }
                    for file in record.files
                ]
            ),
        ),
    )
    _logger.debug("thesis %s has version %d", record.thesis_id, version)


def _withdraw_unlisted(
    connection: Connection[TupleRow], harvest: _Harvest, counts: Counter[str]
) -> None:
    # A collection that listed nothing points to a broken set or a renamed collection rather
    # than to a collection whose theses all left, so its theses stay.
    silent = connection.execute(
        "SELECT collection FROM catalog.theses"
        " EXCEPT SELECT collection FROM catalog.theses WHERE listed_in = %s",
        (harvest.id,),
    ).fetchall()
    for (collection,) in silent:
        _logger.warning("collection %s listed no thesis, none of it is withdrawn", collection)
    withdrawn = connection.execute(
        "UPDATE catalog.theses SET withdrawn = %s"
        " WHERE withdrawn IS NULL AND listed_in IS DISTINCT FROM %s"
        " AND collection IN (SELECT collection FROM catalog.theses WHERE listed_in = %s)"
        " RETURNING id",
        (_NOT_LISTED, harvest.id, harvest.id),
    ).fetchall()
    if withdrawn:
        counts["withdrawn"] += len(withdrawn)
        _logger.info("%d theses are no longer listed in OAI", len(withdrawn))


def _check_pages(
    connection: Connection[TupleRow],
    source: RecordSource,
    stopping: Callable[[], bool],
    counts: Counter[str],
    harvest: _Harvest,
    scope: Collection[ThesisId] | None,
) -> bool:
    query = (
        "SELECT id, withdrawn, listed_in FROM catalog.theses"
        " WHERE page_checked_in IS DISTINCT FROM %s"
    )
    if scope is None:
        pending = connection.execute(query + " ORDER BY id", (harvest.id,)).fetchall()
    else:
        pending = connection.execute(
            query + " AND id = ANY(%s) ORDER BY id", (harvest.id, list(scope))
        ).fetchall()
    for thesis_id, withdrawn, listed_in in pending:
        if stopping():
            return False
        exists = source.page_exists(ThesisId(thesis_id))
        state = withdrawn
        if exists is None:
            counts["pages_unclear"] += 1
        elif not exists:
            state = _PAGE_GONE
            if withdrawn is None:
                counts["withdrawn"] += 1
        elif withdrawn == _PAGE_GONE:
            # A page back on its address does not bring back a thesis that OAI no longer lists.
            state = None if listed_in == harvest.id else _NOT_LISTED
            if state is None:
                counts["restored"] += 1
        connection.execute(
            "UPDATE catalog.theses SET withdrawn = %s, page_checked_in = %s WHERE id = %s",
            (state, harvest.id, thesis_id),
        )
        counts["pages_checked"] += 1
    return True


def _finish_harvest(connection: Connection[TupleRow], harvest: _Harvest, run: Run) -> None:
    with connection.transaction():
        connection.execute(
            "UPDATE catalog.harvests SET finished_run = %s WHERE id = %s", (run.id, harvest.id)
        )
        snapshot = connection.execute(
            "INSERT INTO catalog.snapshots"
            " (harvest_id, run_id, theses, public, text_locked, withdrawn)"
            " SELECT %s, %s, count(*),"
            " count(*) FILTER (WHERE withdrawn IS NULL AND access = %s),"
            " count(*) FILTER (WHERE withdrawn IS NULL AND access = %s),"
            " count(*) FILTER (WHERE withdrawn IS NOT NULL)"
            " FROM catalog.theses RETURNING id",
            (harvest.id, run.id, AccessStatus.PUBLIC, AccessStatus.TEXT_LOCKED),
        ).fetchone()
    _logger.info("harvest %d finished as snapshot %s", harvest.id, snapshot and snapshot[0])
