from collections import Counter
from dataclasses import replace
from datetime import timedelta

import pytest

from explorer.catalog.access import current_access
from explorer.catalog.cards import find_cards
from explorer.catalog.runs import Outcome, finish_run, start_run
from explorer.catalog.sync import Card, synchronize
from explorer.db.connection import DatabaseConfig, connect
from explorer.domain import AccessStatus, ThesisId
from explorer.harvest.dspace import DspaceClient
from explorer.testing.database import TEST_PASSWORD
from explorer.testing.fake_dspace import START, FakeDspace, fake_thesis

pytestmark = pytest.mark.db


def _sync(database: DatabaseConfig, fake: FakeDspace, *, full: bool = False) -> None:
    with (
        connect(database, TEST_PASSWORD) as connection,
        DspaceClient(fake.config(), fake.transport()) as client,
    ):
        run = start_run(connection, "sync")
        counts: Counter[str] = Counter()
        synchronize(connection, client, run, lambda: False, counts, full=full)
        finish_run(connection, run, Outcome.DONE, counts)


def _cards(database: DatabaseConfig, *thesis_ids: str) -> dict[ThesisId, Card]:
    with connect(database, TEST_PASSWORD) as connection:
        return find_cards(connection, [ThesisId(thesis_id) for thesis_id in thesis_ids])


def test_card_comes_from_the_current_version(database: DatabaseConfig) -> None:
    fake = FakeDspace([fake_thesis(1), fake_thesis(2)])
    _sync(database, fake)
    fake.now = START + timedelta(hours=1)
    fake.correct(replace(fake.thesis("fake-0001"), title="Opravený název", year=2025))
    _sync(database, fake)
    assert _cards(database, "fake-0001") == {
        ThesisId("fake-0001"): Card(
            title="Opravený název",
            title_language="cs",
            authors=("Testová, Alena",),
            year=2025,
            faculty="Fakulta zkušebních věd",
            thesis_type="diplomová práce",
            defence_status="O",
        )
    }


def test_card_follows_the_current_version_and_not_the_newest(database: DatabaseConfig) -> None:
    fake = FakeDspace([fake_thesis(1)])
    _sync(database, fake)
    fake.now = START + timedelta(hours=1)
    fake.correct(replace(fake.thesis("fake-0001"), title="Opravený název"))
    _sync(database, fake)
    # Synchronization never points a thesis back to an older version, the test does. With the
    # newest version current, a query that ignores the version passes whenever PostgreSQL
    # returns the newest row last.
    with connect(database, TEST_PASSWORD) as connection:
        connection.execute("UPDATE catalog.theses SET current_version = 1")
    assert _cards(database, "fake-0001")[ThesisId("fake-0001")].title == (
        "Syntetická práce číslo 1"
    )


def test_unknown_thesis_is_missing_and_a_withdrawn_one_keeps_its_card(
    database: DatabaseConfig,
) -> None:
    fake = FakeDspace([fake_thesis(1), fake_thesis(2)])
    _sync(database, fake)
    fake.delete("fake-0002")
    _sync(database, fake, full=True)
    with connect(database, TEST_PASSWORD) as connection:
        withdrawn = current_access(connection, [ThesisId("fake-0002")])[ThesisId("fake-0002")]
    assert withdrawn.status is AccessStatus.WITHDRAWN
    cards = _cards(database, "fake-0001", "fake-0002", "fake-0099")
    assert sorted(cards) == [ThesisId("fake-0001"), ThesisId("fake-0002")]
