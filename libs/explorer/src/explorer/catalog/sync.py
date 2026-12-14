"""Synchronization of the catalog with DSpace: changed records, withdrawals and snapshots.

A harvest reads the records changed since a time, or every record in a full harvest.
Each page of records goes into one transaction together with the position of its
set, so a run that stops or dies continues with the next page. A full harvest then
withdraws the theses that OAI no longer lists. It also checks the pages of the theses in
scope, because a removed thesis can stay in OAI while its page answers 404. A finished
harvest writes a snapshot with the numbers of theses by status. Before the first snapshot
the catalog may hold only some of the theses, so a reader that deletes what the catalog
does not name waits for it (`find_latest_snapshot`), and an index build records the id of
the newest snapshot in its manifest.

The metadata of a record are stored with characters in place of HTML entities. A version
stored before the catalog did that still holds the entities, so each run first rewrites
such a version in place, with the content hash of the unescaped metadata.
"""

import logging
from collections import Counter
from collections.abc import Callable, Collection
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Protocol

from psycopg import Connection, sql
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb

from explorer.catalog.access import access_status, read_access_fields
from explorer.catalog.cards import build_card
from explorer.catalog.runs import Run
from explorer.catalog.versions import (
    decode_files,
    decode_metadata,
    encode_files,
    encode_metadata,
    hash_content,
    unescape_metadata,
)
from explorer.db.connection import passing_failures
from explorer.domain import AccessStatus, RecordPage, ThesisId, ThesisRecord

_logger = logging.getLogger(__name__)
_DELETED = "deleted"
_NOT_LISTED = "not listed"
_PAGE_GONE = "page gone"


class RecordSource(Protocol):
    """The source of the records for `synchronize`, in practice `DspaceClient`.

    An import contract keeps `explorer.catalog` from importing `explorer.harvest`, so the
    catalog names only the methods that it calls.
    """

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
    """Bring the catalog in step with DSpace and return False when `stopping` ended the run early.

    The run continues an unfinished harvest unless `since` asks for a new start or `full`
    for a full harvest. Without `since`, a new harvest starts where the last finished one
    ended, and the first one reads everything. A full harvest checks the pages of the
    theses in `scope`, or of every thesis without it. `counts` gets a key for each kind of
    work and change of the run, such as `pages`, `new_versions`, `withdrawn` or
    `unescaped_versions`, the stored versions rewritten without HTML entities.
    """
    if full and since is not None:
        raise ValueError("a full harvest reads every record, it takes no since")
    with passing_failures(connection, "synchronization lost the database"):
        _unescape_stored_versions(connection, counts)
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


def find_latest_snapshot(connection: Connection[TupleRow]) -> int | None:
    """Return the id of the newest snapshot, or None before the first harvest has finished."""
    with passing_failures(connection, "cannot read the snapshots of the catalog"):
        row = connection.execute("SELECT max(id) FROM catalog.snapshots").fetchone()
    return None if row is None else row[0]


def _unescape_stored_versions(connection: Connection[TupleRow], counts: Counter[str]) -> None:
    # The harvest compares the hash of the unescaped record with the stored one, so
    # a version stored with entities would get a new version with the same content.
    # The regular expression only narrows the versions to read: `unescape_metadata`
    # decides what changes, and it leaves `R&D` as it is.
    rows = connection.execute(
        "SELECT thesis_id, version, datestamp, metadata, files FROM catalog.versions"
        " WHERE metadata::text ~ '&[#A-Za-z]'"
    ).fetchall()
    rewritten = 0
    with connection.transaction():
        for thesis_id, version, datestamp, items, files in rows:
            metadata = decode_metadata(items)
            unescaped = unescape_metadata(metadata)
            if unescaped == metadata:
                continue
            # The content columns come only from the metadata and the files.
            record = ThesisRecord(
                thesis_id=thesis_id,
                datestamp=datestamp,
                deleted=False,
                collection=None,
                metadata=unescaped,
                files=tuple(decode_files(files)),
                access=None,
            )
            columns = _content_columns(record)
            assignments = sql.SQL(", ").join(
                sql.SQL("{} = %s").format(sql.Identifier(name)) for name in columns
            )
            connection.execute(
                sql.SQL(
                    "UPDATE catalog.versions SET {} WHERE thesis_id = %s AND version = %s"
                ).format(assignments),
                (*columns.values(), thesis_id, version),
            )
            rewritten += 1
    if rewritten:
        _logger.info("%d stored versions rewritten without HTML entities", rewritten)
        counts["unescaped_versions"] += rewritten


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
    # A full harvest reads every record, the changed ones too, so an unfinished full harvest
    # also serves a run that asks for changes, and a new harvest would read its pages again.
    # A harvest of changes cannot serve a full run, which replaces it. A run with `since`
    # asks for a new window, so it always starts anew.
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
            _logger.info("harvest %d is abandoned for a new one", unfinished.id)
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
        # The token is an offset into the list. When records drop out of the list, continuing
        # from the offset would skip as many records, so the set is read again from the start.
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
    record = replace(record, metadata=unescape_metadata(record.metadata))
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
        # A record in OAI brings back a thesis that OAI had deleted or stopped listing, but
        # not one whose page is gone: only a check of its page brings that one back.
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


def _insert_version(
    connection: Connection[TupleRow], record: ThesisRecord, version: int, run: Run
) -> None:
    columns = {
        "thesis_id": record.thesis_id,
        "version": version,
        "datestamp": record.datestamp,
        "run_id": run.id,
        **_content_columns(record),
    }
    connection.execute(
        sql.SQL("INSERT INTO catalog.versions ({}) VALUES ({})").format(
            sql.SQL(", ").join(map(sql.Identifier, columns)),
            sql.SQL(", ").join(sql.Placeholder() * len(columns)),
        ),
        tuple(columns.values()),
    )
    _logger.debug("thesis %s has version %d", record.thesis_id, version)


def _content_columns(record: ThesisRecord) -> dict[str, object]:
    # The columns of a version that its content decides, the same for a new version and
    # for a stored one rewritten without HTML entities.
    card = build_card(record)
    return {
        "content_hash": hash_content(record),
        "title": card.title,
        "title_language": card.title_language,
        "authors": list(card.authors),
        "year": card.year,
        "faculty": card.faculty,
        "thesis_type": card.thesis_type,
        "defence_status": card.defence_status,
        "metadata": Jsonb(encode_metadata(record.metadata)),
        "files": Jsonb(encode_files(record.files)),
    }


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
            " count(*) FILTER (WHERE status = %s),"
            " count(*) FILTER (WHERE status = %s),"
            " count(*) FILTER (WHERE status = %s)"
            " FROM catalog.theses RETURNING id",
            (
                harvest.id,
                run.id,
                AccessStatus.PUBLIC,
                AccessStatus.TEXT_LOCKED,
                AccessStatus.WITHDRAWN,
            ),
        ).fetchone()
    _logger.info("harvest %d finished as snapshot %s", harvest.id, snapshot and snapshot[0])
