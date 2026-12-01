from datetime import UTC, datetime

import pytest

from explorer.db.connection import DatabaseConfig, connect
from explorer.domain import ConfigurationError
from explorer.indexes.builds import (
    IndexBuild,
    Manifest,
    find_current_build,
    find_or_start_build,
    save_manifest,
    start_build,
)
from explorer.indexes.specs import IndexSpec
from explorer.models.reference import compute_reference_outputs
from explorer.testing import fake_encoder
from explorer.testing.database import TEST_PASSWORD

pytestmark = pytest.mark.db

_SPEC = IndexSpec.model_validate(
    {
        "name": "chunks.fake",
        "builder": "index.dense.v1",
        "chunking": "test",
        "encoder": {"name": "embed.fake-hash.v1"},
    }
)


def _manifest(revision: int) -> Manifest:
    encoder = fake_encoder.FACTORY.create({"dimension": 16}, "test")
    return Manifest(
        revision=revision,
        snapshot=revision,
        chunks=3,
        theses=2,
        host="fake-host",
        finished_at=datetime(2026, 12, 1, 9, 0, tzinfo=UTC),
        reference_outputs=compute_reference_outputs(encoder),
    )


def test_a_spec_gets_one_build_that_later_runs_continue(database: DatabaseConfig) -> None:
    with connect(database, TEST_PASSWORD) as connection:
        first = find_or_start_build(connection, _SPEC)
        assert find_or_start_build(connection, _SPEC) == first


def test_spec_whose_settings_changed_under_the_same_name_is_refused(
    database: DatabaseConfig,
) -> None:
    changed = IndexSpec.model_validate({**_SPEC.model_dump(), "chunking": "other"})
    with connect(database, TEST_PASSWORD) as connection:
        find_or_start_build(connection, _SPEC)
        with pytest.raises(ConfigurationError, match="give it a new name"):
            find_or_start_build(connection, changed)


def test_build_becomes_current_with_its_first_manifest(database: DatabaseConfig) -> None:
    with connect(database, TEST_PASSWORD) as connection:
        build_id = find_or_start_build(connection, _SPEC)
        assert find_current_build(connection, _SPEC.name) is None
        save_manifest(connection, build_id, _manifest(1))
        current = find_current_build(connection, _SPEC.name)
    assert current is not None
    assert current.spec == _SPEC
    assert current.manifest == _manifest(1)
    assert current.index_build == IndexBuild(build_id, 1)


def test_manifest_of_an_unknown_build_is_refused(database: DatabaseConfig) -> None:
    with (
        connect(database, TEST_PASSWORD) as connection,
        pytest.raises(ValueError, match="no index build has the id 999"),
    ):
        save_manifest(connection, 999, _manifest(1))


def test_new_build_replaces_the_current_one_after_its_first_run(
    database: DatabaseConfig,
) -> None:
    with connect(database, TEST_PASSWORD) as connection:
        old = find_or_start_build(connection, _SPEC)
        save_manifest(connection, old, _manifest(1))
        new = start_build(connection, _SPEC)
        current = find_current_build(connection, _SPEC.name)
        assert current is not None
        assert current.build_id == old
        save_manifest(connection, new, _manifest(2))
        current = find_current_build(connection, _SPEC.name)
    assert current is not None
    assert current.index_build == IndexBuild(new, 2)
