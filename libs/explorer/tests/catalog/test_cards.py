from collections import Counter
from dataclasses import replace
from datetime import timedelta

import pytest

from explorer.catalog.access import current_access
from explorer.catalog.cards import Card, build_card, build_card_lookup, find_cards
from explorer.catalog.runs import Outcome, finish_run, start_run
from explorer.catalog.sync import synchronize
from explorer.db.connection import DatabaseConfig, connect, open_pool
from explorer.domain import AccessStatus, ThesisId, Unavailable
from explorer.harvest.dspace import DspaceClient
from explorer.testing.database import TEST_PASSWORD
from explorer.testing.fake_dspace import START, FakeDspace, fake_thesis
from explorer.testing.records import build_record


def test_card_reads_the_fields_of_a_result() -> None:
    record = build_record(
        ("dc.title", "Zkušební název", "cs_CZ"),
        ("dc.creator", "Testová, Alena", None),
        ("dc.creator", "Zkušební, Karel", None),
        ("dc.date.issued", "2019-06-30", None),
        ("uk.faculty-name.cs", "Fakulta zkušebních věd", "cs_CZ"),
        ("dc.type", "bakalářská práce", "cs_CZ"),
        ("uk.thesis.defenceStatus", "O", None),
    )
    fields = build_card(record)
    assert fields.title == "Zkušební název"
    assert fields.title_language == "cs"
    assert fields.authors == ("Testová, Alena", "Zkušební, Karel")
    assert fields.year == 2019
    assert fields.faculty == "Fakulta zkušebních věd"
    assert fields.thesis_type == "bakalářská práce"
    assert fields.defence_status == "O"


def test_faculty_falls_back_to_the_czech_description() -> None:
    record = build_record(
        ("dc.description.faculty", "Faculty of Testing", "en_US"),
        ("dc.description.faculty", "Fakulta testování", "cs_CZ"),
    )
    assert build_card(record).faculty == "Fakulta testování"


def test_record_without_title_and_year_gives_empty_fields() -> None:
    fields = build_card(build_record(("dc.date.issued", "neznámý", None)))
    assert fields.title == ""
    assert fields.title_language is None
    assert fields.year is None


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


@pytest.mark.db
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


@pytest.mark.db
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


@pytest.mark.db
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


@pytest.mark.db
def test_lookup_reads_cards_through_the_pool_and_a_closed_pool_is_unavailable(
    database: DatabaseConfig,
) -> None:
    _sync(database, FakeDspace([fake_thesis(1), fake_thesis(2)]))
    with open_pool(database, TEST_PASSWORD) as pool:
        look_up = build_card_lookup(pool)
        cards = look_up([ThesisId("fake-0002"), ThesisId("fake-0099")])
    assert list(cards) == [ThesisId("fake-0002")]
    assert cards[ThesisId("fake-0002")].title == "Syntetická práce číslo 2"
    with pytest.raises(Unavailable, match="cannot read the cards of theses"):
        look_up([ThesisId("fake-0001")])
