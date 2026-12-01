"""What every index builder in the registry promises.

The contract parameters of each builder have to name the chunking `CORPUS_CHUNKING`, whose
chunks `fill_chunks` makes. A builder whose contract parameters name another chunking fails
here with a configuration error.
"""

from collections import Counter
from collections.abc import Callable
from pathlib import Path

import pytest

from explorer.db.connection import DatabaseConfig, connect
from explorer.domain import ConfigurationError, ThesisId, Version
from explorer.indexes.builders import INDEX_BUILDER, IndexBuilder
from explorer.indexes.builds import Manifest, find_manifest, start_build
from explorer.indexes.specs import IndexSpec
from explorer.models.embedding import EncoderCache
from explorer.registrations import builtin_registry
from explorer.registry import Need
from explorer.testing.corpus import CORPUS_CHUNKING, corpus_thesis, fill_chunks
from explorer.testing.database import TEST_PASSWORD
from explorer.testing.fake_dspace import FakeDspace
from explorer.texts.chunker import list_chunked_versions, read_version

_REGISTRY = builtin_registry()


def _cases() -> list[object]:
    # Every builder writes to PostgreSQL, so every case is marked db, and model when needed.
    return [
        pytest.param(
            name,
            marks=[
                pytest.mark.db,
                *([pytest.mark.model] if Need.MODEL in registration.needs else []),
            ],
            id=name,
        )
        for name in _REGISTRY.names(INDEX_BUILDER)
        for registration in [_REGISTRY.get(INDEX_BUILDER, name)]
    ]


@pytest.fixture(params=_cases())
def name(request: pytest.FixtureRequest) -> str:
    return request.param


class _Questions:
    """A `stopping` that says yes from the question `stop_at` on, or never without it."""

    def __init__(self, stop_at: int | None = None) -> None:
        self.asked = 0
        self._stop_at = stop_at

    def __call__(self) -> bool:
        self.asked += 1
        return self._stop_at is not None and self.asked >= self._stop_at


def _builder(name: str) -> IndexBuilder:
    return _REGISTRY.get(INDEX_BUILDER, name).load().create_with_contract_params()


def _start(database: DatabaseConfig, name: str) -> int:
    with connect(database, TEST_PASSWORD) as connection:
        return start_build(connection, IndexSpec(name="contract", builder=name))


def _run(
    database: DatabaseConfig,
    name: str,
    build_id: int,
    stopping: Callable[[], bool] = lambda: False,
) -> bool:
    builder = _builder(name)
    with connect(database, TEST_PASSWORD) as connection:
        changes = builder.find_changes(connection, build_id)
        spec = builder.encoder
        encoder = None if spec is None else EncoderCache(_REGISTRY, "cpu").get(spec)
        return builder.build(connection, build_id, changes, encoder, stopping, Counter())


def _is_up_to_date(database: DatabaseConfig, name: str, build_id: int) -> bool:
    with connect(database, TEST_PASSWORD) as connection:
        changes = _builder(name).find_changes(connection, build_id)
    return changes.add == () and changes.remove == ()


def _manifest(database: DatabaseConfig, build_id: int) -> Manifest:
    with connect(database, TEST_PASSWORD) as connection:
        manifest = find_manifest(connection, build_id)
    assert manifest is not None
    return manifest


def _chunks_in_the_chunking(database: DatabaseConfig) -> int:
    with connect(database, TEST_PASSWORD) as connection:
        versions = list_chunked_versions(connection, CORPUS_CHUNKING.name)
        found = [read_version(connection, CORPUS_CHUNKING.name, *key) for key in versions]
    return sum(len(version.chunks) for version in found if version is not None)


def test_build_takes_every_chunk_and_becomes_current(
    database: DatabaseConfig, tmp_path: Path, name: str
) -> None:
    fill_chunks(database, FakeDspace([corpus_thesis(1), corpus_thesis(2)]), tmp_path)
    build_id = _start(database, name)
    with connect(database, TEST_PASSWORD) as connection:
        changes = _builder(name).find_changes(connection, build_id)
    assert changes.add == ((ThesisId("fake-0001"), Version(1)), (ThesisId("fake-0002"), Version(1)))
    assert changes.remove == ()
    assert _run(database, name, build_id)
    assert _is_up_to_date(database, name, build_id)
    manifest = _manifest(database, build_id)
    assert manifest.snapshot == changes.snapshot
    assert (manifest.chunks, manifest.theses) == (_chunks_in_the_chunking(database), 2)
    assert manifest.revision == 1


def test_run_without_changes_keeps_the_revision(
    database: DatabaseConfig, tmp_path: Path, name: str
) -> None:
    fill_chunks(database, FakeDspace([corpus_thesis(1)]), tmp_path)
    build_id = _start(database, name)
    assert _run(database, name, build_id)
    assert _run(database, name, build_id)
    assert _manifest(database, build_id).revision == 1


def test_stopped_build_continues_to_what_a_whole_run_builds(
    database: DatabaseConfig, tmp_path: Path, name: str
) -> None:
    # Long texts, so that a batch can end inside a version.
    theses = [corpus_thesis(number, sentences=9) for number in range(1, 4)]
    fill_chunks(database, FakeDspace(theses), tmp_path)
    whole = _start(database, name)
    assert _run(database, name, whole)
    stopped = _start(database, name)
    # The first question comes before the first write, the second one after it.
    if not _run(database, name, stopped, _Questions(stop_at=2)):
        with connect(database, TEST_PASSWORD) as connection:
            assert find_manifest(connection, stopped) is None
    assert _run(database, name, stopped)
    assert _is_up_to_date(database, name, stopped)
    expected, found = _manifest(database, whole), _manifest(database, stopped)
    assert (found.chunks, found.theses, found.revision) == (
        expected.chunks,
        expected.theses,
        expected.revision,
    )


def test_version_whose_chunks_are_gone_leaves_the_build(
    database: DatabaseConfig, tmp_path: Path, name: str
) -> None:
    fake = FakeDspace([corpus_thesis(1), corpus_thesis(2)])
    fill_chunks(database, fake, tmp_path)
    build_id = _start(database, name)
    assert _run(database, name, build_id)
    fake.withdraw("fake-0002")
    fill_chunks(database, fake, tmp_path, full=True)
    with connect(database, TEST_PASSWORD) as connection:
        changes = _builder(name).find_changes(connection, build_id)
    assert changes.remove == ((ThesisId("fake-0002"), Version(1)),)
    assert changes.add == ()
    assert _run(database, name, build_id)
    assert _is_up_to_date(database, name, build_id)
    manifest = _manifest(database, build_id)
    assert (manifest.chunks, manifest.theses) == (_chunks_in_the_chunking(database), 1)
    assert manifest.revision == 2


def test_version_split_again_is_taken_again(
    database: DatabaseConfig, tmp_path: Path, name: str
) -> None:
    fake = FakeDspace([corpus_thesis(1), corpus_thesis(2)])
    fill_chunks(database, fake, tmp_path)
    build_id = _start(database, name)
    assert _run(database, name, build_id)
    # A locked and unlocked text keeps its version, and the chunker splits it again.
    unlocked = fake.thesis("fake-0001")
    fake.lock_text("fake-0001")
    fill_chunks(database, fake, tmp_path, full=True)
    fake.add(unlocked)
    fill_chunks(database, fake, tmp_path, full=True)
    with connect(database, TEST_PASSWORD) as connection:
        changes = _builder(name).find_changes(connection, build_id)
    assert (ThesisId("fake-0001"), Version(1)) in changes.add
    assert _run(database, name, build_id)
    assert _is_up_to_date(database, name, build_id)
    manifest = _manifest(database, build_id)
    assert (manifest.chunks, manifest.theses) == (_chunks_in_the_chunking(database), 2)
    assert manifest.revision == 2


def test_chunking_that_never_ran_is_a_configuration_error(
    database: DatabaseConfig, name: str
) -> None:
    build_id = _start(database, name)
    with (
        connect(database, TEST_PASSWORD) as connection,
        pytest.raises(ConfigurationError, match="run explorer-batch chunk"),
    ):
        _builder(name).find_changes(connection, build_id)
