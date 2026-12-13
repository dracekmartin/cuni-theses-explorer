from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pytest
from psycopg import sql

from explorer.db.connection import DatabaseConfig, connect, open_pool
from explorer.domain import ConfigurationError, ThesisId, Version
from explorer.indexes import dense
from explorer.indexes.builds import IndexBuild, Manifest, find_or_start_build, save_manifest
from explorer.indexes.current import CurrentBuilds
from explorer.indexes.specs import IndexSpec
from explorer.models.embedding import EncoderCache, EncoderSpec, Vector
from explorer.registrations import builtin_registry
from explorer.testing import fake_encoder
from explorer.testing.corpus import CORPUS_CHUNKING, corpus_thesis, fill_chunks
from explorer.testing.database import TEST_PASSWORD
from explorer.testing.fake_dspace import FakeDspace
from explorer.texts.chunker import read_version

pytestmark = pytest.mark.db

_ENCODER = EncoderSpec("embed.fake-hash.v1", {"dimension": 16})
_SPEC = IndexSpec.model_validate(
    {
        "name": "chunks.fake",
        "builder": "index.dense.v1",
        "chunking": CORPUS_CHUNKING.name,
        "encoder": {"name": _ENCODER.name, **_ENCODER.params},
    }
)


def _build(database: DatabaseConfig, tmp_path: Path, sentences: int = 4) -> int:
    theses = [corpus_thesis(number, sentences) for number in range(1, 4)]
    fill_chunks(database, FakeDspace(theses), tmp_path)
    builder = dense.FACTORY.create(_SPEC.params, "test")
    with connect(database, TEST_PASSWORD) as connection:
        build_id = find_or_start_build(connection, _SPEC)
        changes = builder.find_changes(connection, build_id)
        encoder = EncoderCache(builtin_registry(), "cpu").get(builder.encoder)
        assert builder.build(connection, build_id, changes, encoder, lambda: False, Counter())
    return build_id


def _query(text: str) -> Vector:
    return fake_encoder.FACTORY.create(_ENCODER.params, "test").embed_queries([text])[0]


def _turn_off_sequential_scans(database: DatabaseConfig) -> None:
    # Without sequential scans the planner takes the HNSW index even for a table this small.
    with connect(database, TEST_PASSWORD) as connection:
        connection.execute(
            sql.SQL("ALTER DATABASE {} SET enable_seqscan = off").format(
                sql.Identifier(database.name)
            )
        )


def test_nearest_chunk_to_the_text_of_a_chunk_is_that_chunk(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    build_id = _build(database, tmp_path)
    with connect(database, TEST_PASSWORD) as connection:
        version = read_version(connection, CORPUS_CHUNKING.name, ThesisId("fake-0002"), Version(1))
    assert version is not None
    chunk = version.chunks[1]
    with open_pool(database, TEST_PASSWORD) as pool:
        index = CurrentBuilds(pool, builtin_registry()).find_dense_index(_SPEC.name)
        found = index.find_nearest(_query(chunk.text), 3)
    assert index.index_build == IndexBuild(build_id, 1)
    assert index.encoder == _ENCODER
    assert len(index.reference_outputs.outputs) > 0
    assert [(c.chunk_id, c.thesis_id, c.version, c.source) for c in found[:1]] == [
        (chunk.chunk_id, "fake-0002", 1, "body")
    ]
    # halfvec keeps about three significant digits of each component.
    assert found[0].score == pytest.approx(1, abs=1e-2)
    assert [c.score for c in found] == sorted((c.score for c in found), reverse=True)


def test_hnsw_and_exact_search_return_more_than_forty_chunks_alike(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    _build(database, tmp_path, sentences=20)
    _turn_off_sequential_scans(database)
    query = _query("Věta číslo 7 syntetické práce 2 popisuje jedno téma práce.")
    registry = builtin_registry()
    with open_pool(database, TEST_PASSWORD) as pool:
        approximate = CurrentBuilds(pool, registry).find_dense_index(_SPEC.name)
        exact = CurrentBuilds(pool, registry, exact=True).find_dense_index(_SPEC.name)
        found, expected = approximate.find_nearest(query, 50), exact.find_nearest(query, 50)
    assert len(found) == len(expected) == 50
    # Sentences that differ only in their numbers tie, so the ids at the last place can differ.
    assert [c.score for c in found] == [c.score for c in expected]
    for ranking in (found, expected):
        assert list(ranking) == sorted(ranking, key=lambda c: (-c.score, c.chunk_id))


@pytest.mark.parametrize("ef_search", [1, 1000])
def test_hnsw_returns_the_requested_count_whatever_its_candidate_list(
    database: DatabaseConfig, tmp_path: Path, ef_search: int
) -> None:
    _build(database, tmp_path, sentences=20)
    _turn_off_sequential_scans(database)
    query = _query("Věta číslo 7 syntetické práce 2 popisuje jedno téma práce.")
    with open_pool(database, TEST_PASSWORD) as pool:
        index = CurrentBuilds(pool, builtin_registry()).find_dense_index(_SPEC.name)
        found = index.find_nearest(query, 50, ef_search)
    # A list of one entry still fills the request, because the iterative scan goes on past
    # it, and pgvector takes 1000, its limit.
    assert len(found) == 50


def test_spec_without_a_finished_build_is_a_configuration_error(
    database: DatabaseConfig,
) -> None:
    with connect(database, TEST_PASSWORD) as connection:
        find_or_start_build(connection, _SPEC)
    with (
        open_pool(database, TEST_PASSWORD) as pool,
        pytest.raises(ConfigurationError, match="has no finished build"),
    ):
        CurrentBuilds(pool, builtin_registry()).find_dense_index(_SPEC.name)


def test_spec_of_another_builder_is_a_configuration_error(
    database: DatabaseConfig,
) -> None:
    other = IndexSpec(name="chunks.lexical", builder="index.lexical.v1")
    manifest = Manifest(
        revision=1,
        snapshot=1,
        chunks=0,
        theses=0,
        host="fake-host",
        finished_at=datetime(2026, 12, 1, tzinfo=UTC),
    )
    with connect(database, TEST_PASSWORD) as connection:
        save_manifest(connection, find_or_start_build(connection, other), manifest)
    with (
        open_pool(database, TEST_PASSWORD) as pool,
        pytest.raises(ConfigurationError, match=r"index\.lexical\.v1"),
    ):
        CurrentBuilds(pool, builtin_registry()).find_dense_index(other.name)
