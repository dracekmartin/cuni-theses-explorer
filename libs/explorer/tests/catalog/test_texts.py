from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from datetime import timedelta

import pytest

from explorer.catalog.runs import Outcome, finish_run, start_run
from explorer.catalog.sync import synchronize
from explorer.catalog.texts import list_body_texts, list_metadata_versions, read_version_metadata
from explorer.db.connection import DatabaseConfig, connect
from explorer.domain import MetadataValue, ThesisId, Version, VersionKey
from explorer.harvest.dspace import DspaceClient
from explorer.testing.database import TEST_PASSWORD
from explorer.testing.fake_dspace import START, FakeDspace, fake_thesis

pytestmark = pytest.mark.db


def _sync(
    database: DatabaseConfig,
    fake: FakeDspace,
    *,
    full: bool = False,
    stopping: Callable[[], bool] = lambda: False,
) -> None:
    with (
        connect(database, TEST_PASSWORD) as connection,
        DspaceClient(fake.config(), fake.transport()) as client,
    ):
        run = start_run(connection, "sync")
        synchronize(connection, client, run, stopping, Counter(), full=full)
        finish_run(connection, run, Outcome.DONE, {})


def _ids(database: DatabaseConfig, scope: list[ThesisId] | None = None) -> list[str] | None:
    with connect(database, TEST_PASSWORD) as connection:
        texts = list_body_texts(connection, scope)
    return None if texts is None else [text.thesis_id for text in texts]


def _versions(
    database: DatabaseConfig, scope: list[ThesisId] | None = None
) -> list[VersionKey] | None:
    with connect(database, TEST_PASSWORD) as connection:
        return list_metadata_versions(connection, scope)


def _pages(fake: FakeDspace) -> int:
    return sum(request.url.params.get("verb") == "ListRecords" for request in fake.requests)


def test_bodies_of_public_theses_with_a_text_file_are_listed(database: DatabaseConfig) -> None:
    fake = FakeDspace(
        [fake_thesis(1), replace(fake_thesis(2), body=None), fake_thesis(3), fake_thesis(4)]
    )
    fake.lock_text("fake-0003")
    fake.withdraw("fake-0001")
    _sync(database, fake, full=True)
    # fake-0001 has a page that answers 404, fake-0002 no text file, fake-0003 a locked text.
    assert _ids(database) == ["fake-0004"]


def test_body_names_the_text_file_of_the_current_version(database: DatabaseConfig) -> None:
    fake = FakeDspace([fake_thesis(1)])
    _sync(database, fake)
    fake.now = START + timedelta(hours=1)
    fake.correct(replace(fake.thesis("fake-0001"), body="Opravený text."))
    _sync(database, fake)
    with connect(database, TEST_PASSWORD) as connection:
        (text,) = list_body_texts(connection) or []
    assert text.version == Version(2)
    assert text.size == len(b"Opraven\xc3\xbd text.")
    assert text.url.endswith("/bitstream/fake-0001/2/fake-0001.pdf.txt")


def test_bodies_outside_the_scope_are_left_out(database: DatabaseConfig) -> None:
    _sync(database, FakeDspace([fake_thesis(1), fake_thesis(2)]))
    assert _ids(database, [ThesisId("fake-0002")]) == ["fake-0002"]


def test_catalog_before_its_first_snapshot_lists_no_texts(database: DatabaseConfig) -> None:
    assert _ids(database) is None
    fake = FakeDspace([fake_thesis(number) for number in range(1, 4)])
    # The harvest stops after its first page of records, so the catalog holds some theses.
    _sync(database, fake, stopping=lambda: _pages(fake) >= 1)
    with connect(database, TEST_PASSWORD) as connection:
        assert connection.execute("SELECT count(*) FROM catalog.theses").fetchone() != (0,)
    assert _ids(database) is None
    _sync(database, fake)
    assert _ids(database) == ["fake-0001", "fake-0002", "fake-0003"]


def test_catalog_that_names_no_public_text_lists_none(database: DatabaseConfig) -> None:
    fake = FakeDspace([fake_thesis(1), fake_thesis(2)])
    _sync(database, fake)
    assert _ids(database, [ThesisId("fake-0009")]) is None
    # DSpace refuses every page, and the full harvest withdraws every thesis.
    fake.answer_page("fake-0001", 403)
    fake.answer_page("fake-0002", 403)
    _sync(database, fake, full=True)
    assert _ids(database) is None


def test_metadata_of_every_thesis_that_dspace_shows_is_listed(database: DatabaseConfig) -> None:
    fake = FakeDspace([fake_thesis(1), replace(fake_thesis(2), body=None), fake_thesis(3)])
    fake.lock_text("fake-0003")
    fake.withdraw("fake-0001")
    _sync(database, fake, full=True)
    # fake-0001 is withdrawn, fake-0002 has no text file and fake-0003 a locked text.
    assert _versions(database) == [("fake-0002", 1), ("fake-0003", 1)]
    assert _versions(database, [ThesisId("fake-0003")]) == [("fake-0003", 1)]


def test_metadata_versions_follow_a_corrected_thesis(database: DatabaseConfig) -> None:
    fake = FakeDspace([fake_thesis(1)])
    _sync(database, fake)
    fake.now = START + timedelta(hours=1)
    fake.correct(replace(fake.thesis("fake-0001"), title="Opravený název"))
    _sync(database, fake)
    assert _versions(database) == [("fake-0001", 2)]


def test_catalog_lists_no_metadata_versions_before_its_first_snapshot_or_when_empty(
    database: DatabaseConfig,
) -> None:
    assert _versions(database) is None
    fake = FakeDspace([fake_thesis(1), fake_thesis(2)])
    _sync(database, fake, stopping=lambda: _pages(fake) >= 1)
    assert _versions(database) is None
    _sync(database, fake)
    assert _versions(database, [ThesisId("fake-0009")]) is None


def test_metadata_of_each_version_is_read_back(database: DatabaseConfig) -> None:
    fake = FakeDspace([fake_thesis(1)])
    _sync(database, fake)
    fake.now = START + timedelta(hours=1)
    fake.correct(replace(fake.thesis("fake-0001"), title="Opravený název"))
    _sync(database, fake)
    with connect(database, TEST_PASSWORD) as connection:
        first = read_version_metadata(connection, ThesisId("fake-0001"), Version(1))
        second = read_version_metadata(connection, ThesisId("fake-0001"), Version(2))
        missing = read_version_metadata(connection, ThesisId("fake-0001"), Version(3))
    assert first is not None
    assert second is not None
    assert MetadataValue("dc.title", "Syntetická práce číslo 1", "cs_CZ") in first
    assert MetadataValue("dc.title", "Opravený název", "cs_CZ") in second
    assert MetadataValue("dc.language.iso", "cs_CS", None) in second
    assert missing is None
