from collections import Counter
from dataclasses import replace
from datetime import timedelta

import pytest

from explorer.catalog.runs import Outcome, finish_run, start_run
from explorer.catalog.sync import synchronize
from explorer.catalog.texts import list_body_texts
from explorer.db.connection import DatabaseConfig, connect
from explorer.domain import ThesisId, Version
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
        synchronize(connection, client, run, lambda: False, Counter(), full=full)
        finish_run(connection, run, Outcome.DONE, {})


def _ids(database: DatabaseConfig, scope: list[ThesisId] | None = None) -> list[str]:
    with connect(database, TEST_PASSWORD) as connection:
        return [text.thesis_id for text in list_body_texts(connection, scope)]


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
        (text,) = list_body_texts(connection)
    assert text.version == Version(2)
    assert text.size == len(b"Opraven\xc3\xbd text.")
    assert text.url.endswith("/bitstream/fake-0001/2/fake-0001.pdf.txt")


def test_bodies_outside_the_scope_are_left_out(database: DatabaseConfig) -> None:
    _sync(database, FakeDspace([fake_thesis(1), fake_thesis(2)]))
    assert _ids(database, [ThesisId("fake-0002")]) == ["fake-0002"]
