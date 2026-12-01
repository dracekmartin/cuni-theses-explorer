from dataclasses import replace
from pathlib import Path

import pytest

from explorer.catalog.sync import find_latest_snapshot
from explorer.db.connection import DatabaseConfig, connect, open_pool
from explorer.domain import ThesisId, Version
from explorer.indexes.current import CurrentBuilds
from explorer.registrations import builtin_registry
from explorer.testing import fake_encoder
from explorer.testing.corpus import (
    CORPUS_CHUNKING,
    CORPUS_INDEX,
    SyntheticCorpus,
    corpus_thesis,
    fill_chunks,
)
from explorer.testing.database import TEST_PASSWORD
from explorer.testing.fake_dspace import FakeDspace
from explorer.testing.fake_index import FAKE_ENCODER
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


def _nearest(corpus: SyntheticCorpus, text: str, count: int = 10) -> list[tuple[str, int]]:
    query = fake_encoder.FACTORY.create(FAKE_ENCODER.params, "test").embed_queries([text])[0]
    with open_pool(corpus.database, TEST_PASSWORD) as pool:
        builds = CurrentBuilds(pool, builtin_registry(), exact=True)
        found = builds.find_dense_index(CORPUS_INDEX.name).find_nearest(query, count)
    return [(chunk.thesis_id, chunk.version) for chunk in found]


def _theses(corpus: SyntheticCorpus, text: str) -> set[str]:
    return {thesis for thesis, _ in _nearest(corpus, text)}


def test_updated_corpus_finds_a_thesis_by_the_words_of_its_text(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    corpus = SyntheticCorpus(database, tmp_path)
    corpus.update()
    assert _nearest(corpus, "sluneční energie v bateriích")[0] == ("fake-0001", 1)
    assert _nearest(corpus, "neural networks for medical images")[0] == ("fake-0003", 1)


def test_withdrawn_thesis_stays_in_the_index_until_its_chunks_go(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    corpus = SyntheticCorpus(database, tmp_path)
    corpus.update()
    corpus.fake.withdraw("fake-0001")
    corpus.synchronize()
    # Until the next runs of chunk and index build, the visibility guard hides it.
    assert "fake-0001" in _theses(corpus, "sluneční energie v bateriích")
    corpus.chunk()
    corpus.build_index()
    assert "fake-0001" not in _theses(corpus, "sluneční energie v bateriích")


def test_locked_text_stays_in_the_index_until_its_chunks_go(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    corpus = SyntheticCorpus(database, tmp_path)
    corpus.update()
    corpus.fake.lock_text("fake-0002")
    corpus.synchronize()
    assert "fake-0002" in _theses(corpus, "strategická videohra")
    corpus.chunk()
    corpus.build_index()
    assert "fake-0002" not in _theses(corpus, "strategická videohra")


def test_corrected_thesis_moves_to_its_new_version_after_its_chunks(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    corpus = SyntheticCorpus(database, tmp_path)
    corpus.update()
    corrected = replace(corpus.fake.thesis("fake-0004"), body="Dějiny vinařství na jižní Moravě.")
    corpus.fake.correct(corrected)
    corpus.synchronize()
    assert ("fake-0004", 1) in _nearest(corpus, "dějiny pivovarnictví")
    corpus.chunk()
    corpus.build_index()
    found = _nearest(corpus, "dějiny vinařství na jižní Moravě")
    assert found[0] == ("fake-0004", 2)
    assert ("fake-0004", 1) not in found
