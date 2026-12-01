"""Scenario S6: a search over the synthetic corpus follows what DSpace publishes now."""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from explorer.db.connection import DatabaseConfig, open_pool
from explorer.domain import ThesisId, Unavailable
from explorer.indexes.current import CurrentBuilds
from explorer.models.embedding import EncoderCache
from explorer.registrations import builtin_registry
from explorer.search.analysis import QueryAnalyzer
from explorer.search.platform import PlatformWrapper
from explorer.search.setups import load_setup
from explorer.search.visibility import build_access_lookup
from explorer.testing.corpus import CORPUS_INDEX, SyntheticCorpus
from explorer.testing.database import TEST_PASSWORD

pytestmark = pytest.mark.db

_SETUP = f"""
name = "flow"
output = "theses"

[steps.chunks]
type = "source.dense.v1"
index = "{CORPUS_INDEX.name}"

[steps.theses]
type = "aggregate.best.v1"
input = "chunks"

[query_language]
type = "language.simplemma.v1"
"""


@pytest.fixture
def corpus(database: DatabaseConfig, tmp_path: Path) -> SyntheticCorpus:
    corpus = SyntheticCorpus(database, tmp_path / "files")
    corpus.update()
    return corpus


@pytest.fixture
def pool(corpus: SyntheticCorpus) -> Iterator[ConnectionPool[Connection[TupleRow]]]:
    with open_pool(corpus.database, TEST_PASSWORD) as pool:
        yield pool


def _platform(pool: ConnectionPool[Connection[TupleRow]], folder: Path) -> PlatformWrapper:
    path = folder / "flow.toml"
    path.write_text(_SETUP, encoding="utf-8")
    registry = builtin_registry()
    builds = CurrentBuilds(pool, registry, exact=True)
    setup = load_setup(path, registry, builds, EncoderCache(registry, "cpu"))
    return PlatformWrapper(setup, build_access_lookup(pool))


def _found(platform: PlatformWrapper, text: str) -> list[tuple[str, int]]:
    theses = platform.search(text, None, 10).theses.candidates
    return [(thesis.thesis_id, thesis.version) for thesis in theses]


def _theses(platform: PlatformWrapper, text: str) -> set[str]:
    return {thesis for thesis, _ in _found(platform, text)}


def _raw_found(platform: PlatformWrapper, text: str) -> list[tuple[str, int]]:
    # What the searcher finds before the visibility guard, from the entries of the build.
    setup = platform.setup
    query = QueryAnalyzer(setup.encoders, setup.language_detector).analyze(text, None)
    theses = setup.searcher.search(query, 10).theses.candidates
    return [(thesis.thesis_id, thesis.version) for thesis in theses]


def _raw_theses(platform: PlatformWrapper, text: str) -> set[str]:
    return {thesis for thesis, _ in _raw_found(platform, text)}


def test_search_finds_a_thesis_by_the_words_of_its_text(
    pool: ConnectionPool[Connection[TupleRow]], tmp_path: Path
) -> None:
    platform = _platform(pool, tmp_path)
    assert _found(platform, "sluneční energie v bateriích")[0] == ("fake-0001", 1)
    assert _found(platform, "neural networks for medical images")[0] == ("fake-0003", 1)


def test_withdrawn_thesis_is_hidden_at_once_and_its_chunks_go_with_the_next_runs(
    corpus: SyntheticCorpus, pool: ConnectionPool[Connection[TupleRow]], tmp_path: Path
) -> None:
    platform = _platform(pool, tmp_path)
    corpus.fake.withdraw("fake-0001")
    corpus.synchronize()
    assert "fake-0001" not in _theses(platform, "sluneční energie v bateriích")
    # The guard hides it while the build still has its chunks.
    assert "fake-0001" in _raw_theses(platform, "sluneční energie v bateriích")
    corpus.chunk()
    corpus.build_index()
    assert "fake-0001" not in _raw_theses(platform, "sluneční energie v bateriích")


def test_locked_text_hides_the_body_chunks_at_once_and_they_go_with_the_next_runs(
    corpus: SyntheticCorpus, pool: ConnectionPool[Connection[TupleRow]], tmp_path: Path
) -> None:
    platform = _platform(pool, tmp_path)
    corpus.fake.lock_text("fake-0002")
    corpus.synchronize()
    assert "fake-0002" not in _theses(platform, "strategická videohra")
    assert "fake-0002" in _raw_theses(platform, "strategická videohra")
    corpus.chunk()
    corpus.build_index()
    assert "fake-0002" not in _raw_theses(platform, "strategická videohra")


def test_corrected_thesis_shows_only_in_its_new_version(
    corpus: SyntheticCorpus, pool: ConnectionPool[Connection[TupleRow]], tmp_path: Path
) -> None:
    platform = _platform(pool, tmp_path)
    corrected = replace(corpus.fake.thesis("fake-0004"), body="Dějiny vinařství na jižní Moravě.")
    corpus.fake.correct(corrected)
    corpus.synchronize()
    # The build still has only the chunks of version 1, which the guard hides now.
    assert "fake-0004" not in _theses(platform, "dějiny pivovarnictví")
    assert ("fake-0004", 1) in _raw_found(platform, "dějiny pivovarnictví")
    corpus.chunk()
    corpus.build_index()
    found = _found(platform, "dějiny vinařství na jižní Moravě")
    assert found[0] == ("fake-0004", 2)
    assert ("fake-0004", 1) not in found


def test_lookup_over_a_closed_pool_raises_unavailable(database: DatabaseConfig) -> None:
    with open_pool(database, TEST_PASSWORD) as pool:
        look_up = build_access_lookup(pool)
    with pytest.raises(Unavailable, match="cannot read the access of theses"):
        look_up([ThesisId("fake-0001")])
