from collections import Counter
from collections.abc import Callable, Collection
from dataclasses import replace
from datetime import datetime, timedelta

import pytest
from psycopg import DataError
from psycopg.types.json import Jsonb

from explorer.catalog.access import current_access
from explorer.catalog.runs import Outcome, finish_run, start_run
from explorer.catalog.sync import synchronize
from explorer.catalog.versions import decode_files, hash_content
from explorer.db.connection import DatabaseConfig, connect
from explorer.domain import (
    AccessStatus,
    MetadataValue,
    RecordPage,
    ThesisAccess,
    ThesisId,
    Version,
)
from explorer.harvest.dspace import DspaceClient
from explorer.testing.database import TEST_PASSWORD
from explorer.testing.fake_dspace import (
    OLD_THESIS_COLLECTION,
    OTHER_COLLECTION,
    START,
    FakeDspace,
    fake_thesis,
)
from explorer.testing.records import build_record

pytestmark = pytest.mark.db

_TABLES = "catalog.snapshots, catalog.versions, catalog.theses, catalog.harvest_sets," + (
    " catalog.harvests, catalog.runs"
)


def _sync(
    database: DatabaseConfig,
    fake: FakeDspace,
    *,
    full: bool = False,
    since: datetime | None = None,
    scope: Collection[ThesisId] | None = None,
    stopping: Callable[[], bool] = lambda: False,
) -> tuple[bool, Counter[str]]:
    counts: Counter[str] = Counter()
    with (
        connect(database, TEST_PASSWORD) as connection,
        DspaceClient(fake.config(), fake.transport()) as client,
    ):
        run = start_run(connection, "sync")
        finished = synchronize(
            connection, client, run, stopping, counts, full=full, since=since, scope=scope
        )
        finish_run(connection, run, Outcome.DONE if finished else Outcome.STOPPED, counts)
    return finished, counts


def _theses(database: DatabaseConfig) -> dict[str, tuple[int, str, str | None]]:
    with connect(database, TEST_PASSWORD) as connection:
        rows = connection.execute(
            "SELECT id, current_version, access, withdrawn FROM catalog.theses"
        ).fetchall()
    return {row[0]: (row[1], row[2], row[3]) for row in rows}


def _titles(database: DatabaseConfig) -> list[tuple[str, int, str]]:
    with connect(database, TEST_PASSWORD) as connection:
        return connection.execute(
            "SELECT thesis_id, version, title FROM catalog.versions ORDER BY thesis_id, version"
        ).fetchall()


def _state(database: DatabaseConfig) -> tuple[list[tuple[object, ...]], ...]:
    with connect(database, TEST_PASSWORD) as connection:
        theses = connection.execute(
            "SELECT id, current_version, datestamp, collection, access, access_fields, withdrawn"
            " FROM catalog.theses ORDER BY id"
        ).fetchall()
        versions = connection.execute(
            "SELECT thesis_id, version, content_hash, title, authors, metadata, files"
            " FROM catalog.versions ORDER BY thesis_id, version"
        ).fetchall()
    return theses, versions


def _empty_catalog(database: DatabaseConfig) -> None:
    with connect(database, TEST_PASSWORD) as connection:
        connection.execute(f"TRUNCATE {_TABLES} RESTART IDENTITY CASCADE")


def _list_records(fake: FakeDspace) -> int:
    return sum(request.url.params.get("verb") == "ListRecords" for request in fake.requests)


def _pages_checked(fake: FakeDspace) -> int:
    return sum(request.url.path.startswith("/handle/") for request in fake.requests)


def _corpus() -> FakeDspace:
    theses = [fake_thesis(number) for number in range(1, 6)]
    theses.append(replace(fake_thesis(6), collection=OLD_THESIS_COLLECTION))
    theses.append(replace(fake_thesis(7), collection=OTHER_COLLECTION))
    return FakeDspace(theses, page_size=2)


def test_first_run_stores_the_theses_of_the_thesis_collections(database: DatabaseConfig) -> None:
    finished, counts = _sync(database, _corpus())
    assert finished
    theses = _theses(database)
    assert sorted(theses) == [f"fake-{number:04d}" for number in range(1, 7)]
    assert set(theses.values()) == {(1, "public", None)}
    assert counts["new_theses"] == 6
    with connect(database, TEST_PASSWORD) as connection:
        snapshot = connection.execute("SELECT theses, public FROM catalog.snapshots").fetchall()
    assert snapshot == [(6, 6)]


def test_snapshot_counts_a_withdrawn_thesis_as_withdrawn_even_with_a_locked_text(
    database: DatabaseConfig,
) -> None:
    fake = _corpus()
    _sync(database, fake)
    fake.lock_text("fake-0003")
    fake.lock_text("fake-0004")
    fake.withdraw("fake-0004")
    fake.delete("fake-0005")
    _sync(database, fake, full=True)
    with connect(database, TEST_PASSWORD) as connection:
        snapshot = connection.execute(
            "SELECT theses, public, text_locked, withdrawn FROM catalog.snapshots ORDER BY id"
        ).fetchall()
    assert snapshot[-1] == (6, 3, 1, 2)


def test_result_fields_are_stored_with_the_version(database: DatabaseConfig) -> None:
    thesis = replace(fake_thesis(1), title="Zkušební název", year=2021)
    _sync(database, FakeDspace([thesis]))
    with connect(database, TEST_PASSWORD) as connection:
        row = connection.execute(
            "SELECT title, title_language, authors, year, faculty, thesis_type, defence_status"
            " FROM catalog.versions"
        ).fetchone()
    assert row == (
        "Zkušební název",
        "cs",
        ["Testová, Alena"],
        2021,
        "Fakulta zkušebních věd",
        "diplomová práce",
        "O",
    )


def test_next_run_reads_from_the_end_of_the_last_harvest(database: DatabaseConfig) -> None:
    fake = _corpus()
    _sync(database, fake)
    fake.now = START + timedelta(hours=1)
    fake.requests.clear()
    _, counts = _sync(database, fake)
    first = next(r for r in fake.requests if r.url.params.get("verb") == "ListRecords")
    assert first.url.params["from"] == "2026-11-01T12:00:00Z"
    assert counts["records"] == 0


def test_record_saved_again_without_a_change_makes_no_new_version(
    database: DatabaseConfig,
) -> None:
    fake = _corpus()
    _sync(database, fake)
    fake.now = START + timedelta(hours=1)
    fake.correct(fake.thesis("fake-0001"))
    _, counts = _sync(database, fake)
    assert counts["records"] == 1
    assert counts["new_versions"] == 0
    assert _theses(database)["fake-0001"][0] == 1


def test_changed_metadata_makes_a_new_version(database: DatabaseConfig) -> None:
    fake = _corpus()
    _sync(database, fake)
    fake.now = START + timedelta(hours=1)
    fake.correct(replace(fake.thesis("fake-0001"), title="Opravený název"))
    _, counts = _sync(database, fake)
    assert counts["new_versions"] == 1
    assert [row for row in _titles(database) if row[0] == "fake-0001"] == [
        ("fake-0001", 1, "Syntetická práce číslo 1"),
        ("fake-0001", 2, "Opravený název"),
    ]
    with connect(database, TEST_PASSWORD) as connection:
        access = current_access(connection, [ThesisId("fake-0001")])
    assert access == {ThesisId("fake-0001"): ThesisAccess(Version(2), AccessStatus.PUBLIC)}


_ESCAPED_TITLE = "&quot;Zelená&quot; střecha &amp;amp; město"


def test_record_with_html_entities_is_stored_with_characters(database: DatabaseConfig) -> None:
    _sync(database, FakeDspace([replace(fake_thesis(1), title=_ESCAPED_TITLE)]))
    with connect(database, TEST_PASSWORD) as connection:
        row = connection.execute("SELECT title, metadata FROM catalog.versions").fetchone()
    assert row is not None
    assert row[0] == '"Zelená" střecha & město'
    assert ["dc.title", '"Zelená" střecha & město', "cs_CZ"] in row[1]


def test_version_stored_with_entities_is_rewritten_and_the_harvest_keeps_it(
    database: DatabaseConfig,
) -> None:
    fake = FakeDspace([replace(fake_thesis(1), title=_ESCAPED_TITLE), fake_thesis(2)])
    _sync(database, fake)
    _, unescaped = _state(database)
    # The version as a harvest stored it before 2026-12-14: the title and its hash with the
    # entities of DSpace.
    with connect(database, TEST_PASSWORD) as connection:
        row = connection.execute(
            "SELECT metadata, files FROM catalog.versions WHERE thesis_id = 'fake-0001'"
        ).fetchone()
        assert row is not None
        metadata = [
            (field, _ESCAPED_TITLE if field == "dc.title" else value, language)
            for field, value, language in row[0]
        ]
        escaped = build_record(*metadata, files=tuple(decode_files(row[1])))
        connection.execute(
            "UPDATE catalog.versions SET title = %s, metadata = %s, content_hash = %s"
            " WHERE thesis_id = 'fake-0001'",
            (_ESCAPED_TITLE, Jsonb(metadata), hash_content(escaped)),
        )
    _, counts = _sync(database, fake, full=True)
    assert counts["unescaped_versions"] == 1
    assert counts["records"] == 2
    assert counts["new_versions"] == 0
    assert _state(database)[1] == unescaped
    fake = _corpus()
    _sync(database, fake)
    fake.now = START + timedelta(hours=1)
    fake.correct(replace(fake.thesis("fake-0002"), body="Opravený text práce."))
    _sync(database, fake)
    assert _theses(database)["fake-0002"][0] == 2


def test_locked_text_changes_the_access_of_the_current_version(database: DatabaseConfig) -> None:
    fake = _corpus()
    _sync(database, fake)
    fake.now = START + timedelta(hours=1)
    fake.lock_text("fake-0003", touch=True)
    _, counts = _sync(database, fake)
    assert _theses(database)["fake-0003"] == (1, "text locked", None)
    assert counts["access_changes"] == 1
    assert counts["new_versions"] == 0


def test_lock_that_keeps_the_datestamp_shows_after_a_full_run(database: DatabaseConfig) -> None:
    fake = _corpus()
    _sync(database, fake)
    fake.now = START + timedelta(hours=1)
    fake.lock_text("fake-0003")
    _sync(database, fake)
    assert _theses(database)["fake-0003"][1] == "public"
    _sync(database, fake, full=True)
    assert _theses(database)["fake-0003"][1] == "text locked"


def test_full_run_withdraws_a_thesis_whose_page_is_gone(database: DatabaseConfig) -> None:
    fake = _corpus()
    _sync(database, fake)
    fake.withdraw("fake-0004")
    _, counts = _sync(database, fake, full=True)
    assert _theses(database)["fake-0004"] == (1, "public", "page gone")
    assert counts["withdrawn"] == 1
    with connect(database, TEST_PASSWORD) as connection:
        access = current_access(connection, [ThesisId("fake-0004"), ThesisId("fake-0099")])
    assert access == {ThesisId("fake-0004"): ThesisAccess(Version(1), AccessStatus.WITHDRAWN)}


def test_thesis_back_on_its_page_is_restored_by_the_next_full_run(
    database: DatabaseConfig,
) -> None:
    fake = _corpus()
    fake.withdraw("fake-0004")
    _sync(database, fake, full=True)
    fake.add(replace(fake.thesis("fake-0004"), page_gone=False))
    _, counts = _sync(database, fake, full=True)
    assert _theses(database)["fake-0004"][2] is None
    assert counts["restored"] == 1


def test_full_run_checks_only_the_pages_of_the_scope(database: DatabaseConfig) -> None:
    fake = _corpus()
    fake.withdraw("fake-0004")
    fake.withdraw("fake-0005")
    _sync(database, fake, full=True, scope=[ThesisId("fake-0004"), ThesisId("fake-0001")])
    assert _pages_checked(fake) == 2
    theses = _theses(database)
    assert theses["fake-0004"][2] == "page gone"
    assert theses["fake-0005"][2] is None


def test_deleted_record_withdraws_the_thesis(database: DatabaseConfig) -> None:
    fake = _corpus()
    _sync(database, fake)
    fake.now = START + timedelta(hours=1)
    fake.delete("fake-0002")
    _sync(database, fake)
    assert _theses(database)["fake-0002"] == (1, "public", "deleted")


def test_thesis_missing_from_a_full_listing_is_withdrawn(database: DatabaseConfig) -> None:
    fake = _corpus()
    _sync(database, fake)
    fake.remove("fake-0005")
    _sync(database, fake, full=True, scope=[ThesisId("fake-0001")])
    assert _theses(database)["fake-0005"][2] == "not listed"
    assert _theses(database)["fake-0001"][2] is None


def test_full_listing_without_any_thesis_withdraws_nothing(database: DatabaseConfig) -> None:
    fake = _corpus()
    _sync(database, fake)
    for number in range(1, 7):
        fake.remove(f"fake-{number:04d}")
    _sync(database, fake, full=True, scope=[ThesisId("fake-0099")])
    assert {state[2] for state in _theses(database).values()} == {None}


def test_collection_that_lists_nothing_keeps_its_theses(database: DatabaseConfig) -> None:
    fake = _corpus()
    _sync(database, fake)
    # fake-0006 is the only thesis of the old collection, as if its set answered empty.
    fake.remove("fake-0006")
    fake.remove("fake-0005")
    _sync(database, fake, full=True, scope=[])
    theses = _theses(database)
    assert theses["fake-0006"][2] is None
    assert theses["fake-0005"][2] == "not listed"


def test_page_back_does_not_restore_a_thesis_that_oai_no_longer_lists(
    database: DatabaseConfig,
) -> None:
    fake = _corpus()
    fake.withdraw("fake-0004")
    _sync(database, fake, full=True)
    fake.remove("fake-0004")
    fake.answer_page("fake-0004", 200)
    _, counts = _sync(database, fake, full=True)
    assert _theses(database)["fake-0004"][2] == "not listed"
    assert counts["restored"] == 0


def test_page_that_fails_or_refuses_lets_the_full_run_finish(database: DatabaseConfig) -> None:
    fake = _corpus()
    fake.answer_page("fake-0002", 500)
    fake.answer_page("fake-0003", 403)
    finished, counts = _sync(database, fake, full=True)
    assert finished
    theses = _theses(database)
    assert theses["fake-0002"][2] is None
    assert theses["fake-0003"][2] == "page gone"
    assert counts["pages_unclear"] == 1


def test_full_harvest_takes_no_since(database: DatabaseConfig) -> None:
    with pytest.raises(ValueError, match="takes no since"):
        _sync(database, _corpus(), full=True, since=START)


def test_stale_record_listed_first_makes_no_version(database: DatabaseConfig) -> None:
    _sync(database, FakeDspace([replace(fake_thesis(1), stale_duplicate=True)]))
    assert _titles(database) == [("fake-0001", 1, "Syntetická práce číslo 1")]


def test_record_older_than_the_catalog_changes_nothing(database: DatabaseConfig) -> None:
    fake = _corpus()
    _sync(database, fake)
    thesis = fake.thesis("fake-0001")
    fake.add(replace(thesis, title="Starší název", datestamp=thesis.datestamp - timedelta(days=1)))
    _, counts = _sync(database, fake, full=True)
    assert counts["stale_records"] == 1
    assert _theses(database)["fake-0001"][0] == 1


def test_record_that_changes_during_a_stopped_harvest_is_not_skipped(
    database: DatabaseConfig,
) -> None:
    fake = _corpus()
    _sync(database, fake)
    fake.now = START + timedelta(hours=1)
    for number in (1, 2, 3):
        thesis = fake.thesis(f"fake-{number:04d}")
        fake.correct(replace(thesis, title=f"Opravená práce {number}"))
    fake.requests.clear()
    _sync(database, fake, stopping=lambda: _list_records(fake) >= 1)
    # Changed again after the start of the harvest, the list without an upper bound keeps it.
    fake.now = START + timedelta(hours=2)
    fake.correct(replace(fake.thesis("fake-0001"), title="Znovu opravená práce 1"))
    assert _sync(database, fake)[0]
    titles = {row[0]: row[2] for row in _titles(database)}
    assert titles["fake-0003"] == "Opravená práce 3"


def test_set_that_shrinks_during_a_stopped_harvest_is_read_again(
    database: DatabaseConfig,
) -> None:
    fake = _corpus()
    _sync(database, fake, full=True, stopping=lambda: _list_records(fake) >= 1)
    fake.remove("fake-0001")
    _, counts = _sync(database, fake, full=True)
    theses = _theses(database)
    assert "fake-0003" in theses
    assert theses["fake-0001"][2] is not None
    assert counts["sets_read_again"] == 1


class _PoisonedSecondPage:
    """Adds a record that PostgreSQL refuses to the second page, after the good ones."""

    def __init__(self, client: DspaceClient) -> None:
        self._client = client
        self._pages = 0
        self.fetch_server_time = client.fetch_server_time
        self.fetch_thesis_sets = client.fetch_thesis_sets
        self.page_exists = client.page_exists

    def fetch_records(self, set_spec: str, since: datetime | None, token: str | None) -> RecordPage:
        page = self._client.fetch_records(set_spec, since, token)
        self._pages += 1
        if self._pages != 2:
            return page
        bad = replace(page.records[0], thesis_id=ThesisId("fake-9999"))
        bad = replace(bad, metadata=(MetadataValue("dc.title", "nul \x00 byte", None),))
        return replace(page, records=(*page.records, bad))


def test_page_that_fails_leaves_neither_its_records_nor_its_position(
    database: DatabaseConfig,
) -> None:
    fake = _corpus()
    with (
        connect(database, TEST_PASSWORD) as connection,
        DspaceClient(fake.config(), fake.transport()) as client,
    ):
        run = start_run(connection, "sync")
        with pytest.raises(DataError):
            synchronize(connection, _PoisonedSecondPage(client), run, lambda: False, Counter())
        tokens = connection.execute("SELECT token FROM catalog.harvest_sets ORDER BY set_spec")
        first_token = tokens.fetchall()[0][0]
    assert sorted(_theses(database)) == ["fake-0001", "fake-0002"]
    assert first_token == fake.requests[-1].url.params["resumptionToken"]


def test_from_starts_a_new_window_instead_of_the_unfinished_harvest(
    database: DatabaseConfig,
) -> None:
    fake = _corpus()
    _sync(database, fake, stopping=lambda: _list_records(fake) >= 1)
    since = START - timedelta(days=1)
    fake.requests.clear()
    assert _sync(database, fake, since=since)[0]
    first = next(r for r in fake.requests if r.url.params.get("verb") == "ListRecords")
    assert first.url.params["from"] == "2026-10-31T12:00:00Z"
    with connect(database, TEST_PASSWORD) as connection:
        abandoned = connection.execute("SELECT abandoned FROM catalog.harvests ORDER BY id")
        assert abandoned.fetchall() == [(True,), (False,)]


@pytest.mark.parametrize("pages", [1, 2, 3, 4])
def test_stopped_harvest_continues_to_the_same_catalog(
    database: DatabaseConfig, pages: int
) -> None:
    whole = _corpus()
    assert _sync(database, whole, full=True)[0]
    expected = _state(database)
    _empty_catalog(database)
    fake = _corpus()
    finished, _ = _sync(database, fake, full=True, stopping=lambda: _list_records(fake) >= pages)
    assert not finished
    assert _list_records(fake) == pages
    assert _sync(database, fake, full=True)[0]
    assert _state(database) == expected
    # No page was read twice: the stopped and the second run read what one run reads.
    assert _list_records(fake) == _list_records(whole)
    assert _pages_checked(fake) == _pages_checked(whole)


def test_stopped_check_of_pages_continues_without_checking_a_page_twice(
    database: DatabaseConfig,
) -> None:
    fake = _corpus()
    fake.withdraw("fake-0005")
    finished, _ = _sync(database, fake, full=True, stopping=lambda: _pages_checked(fake) >= 2)
    assert not finished
    assert _sync(database, fake, full=True)[0]
    assert _pages_checked(fake) == 6
    assert _theses(database)["fake-0005"][2] == "page gone"
