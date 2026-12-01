from pathlib import Path

import pytest

from explorer.catalog.sync import find_latest_snapshot
from explorer.db.connection import DatabaseConfig, connect
from explorer.domain import ThesisId, Version
from explorer.testing.corpus import CORPUS_CHUNKING, corpus_thesis, fill_chunks
from explorer.testing.database import TEST_PASSWORD
from explorer.testing.fake_dspace import FakeDspace
from explorer.texts.chunker import list_chunked_versions, read_version

pytestmark = pytest.mark.db


def test_each_sentence_of_a_corpus_thesis_is_a_chunk(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    fill_chunks(database, FakeDspace([corpus_thesis(1, sentences=3)]), tmp_path)
    with connect(database, TEST_PASSWORD) as connection:
        version = read_version(connection, CORPUS_CHUNKING.name, ThesisId("fake-0001"), Version(1))
        snapshot = find_latest_snapshot(connection)
    assert version is not None
    assert [chunk.text.split()[2] for chunk in version.chunks] == ["1", "2", "3"]
    assert snapshot is not None


def test_next_fill_takes_the_chunks_of_a_withdrawn_thesis_away(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    fake = FakeDspace([corpus_thesis(1), corpus_thesis(2)])
    fill_chunks(database, fake, tmp_path)
    fake.withdraw("fake-0001")
    fill_chunks(database, fake, tmp_path, full=True)
    with connect(database, TEST_PASSWORD) as connection:
        versions = list_chunked_versions(connection, CORPUS_CHUNKING.name)
    assert set(versions) == {(ThesisId("fake-0002"), Version(1))}
