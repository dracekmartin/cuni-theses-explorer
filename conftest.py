"""Rules for tests that need PostgreSQL, a real model or a real service."""

import os
import sys
from collections.abc import Generator, Iterator

import pytest

from explorer.db.connection import DatabaseConfig
from explorer.domain import Unavailable
from explorer.testing import database as test_databases

# A skipped test of these kinds would look like a pass while its check never ran.
_NEVER_SKIP = ("db", "model")


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add the option that turns on the tests marked network."""
    parser.addoption(
        "--network",
        action="store_true",
        help="also run the tests marked network, which call real external services",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip the tests marked network unless the run asked for them, and linux off Linux."""
    network = pytest.mark.skip(reason="calls a real external service, run with --network")
    linux = pytest.mark.skip(reason="sends a real signal, which only Linux delivers")
    for item in items:
        if item.get_closest_marker("network") is not None and not config.getoption("--network"):
            item.add_marker(network)
        if item.get_closest_marker("linux") is not None and sys.platform != "linux":
            item.add_marker(linux)


def _must_not_skip(item: pytest.Item) -> bool:
    # CI runs on Linux, so a test with a real signal is skipped only off Linux, such as on
    # the Windows computer of the maintainer.
    if item.get_closest_marker("linux") is not None and sys.platform != "linux":
        return False
    if any(item.get_closest_marker(name) is not None for name in _NEVER_SKIP):
        return True
    return item.get_closest_marker("network") is not None and bool(
        item.config.getoption("--network")
    )


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    """Turn a skip of a test that needs infrastructure into a failure."""
    del call
    report = yield
    if report.skipped and not hasattr(report, "wasxfail") and _must_not_skip(item):
        report.outcome = "failed"
        report.longrepr = f"a test that needs infrastructure must not skip: {report.longrepr}"
    return report


@pytest.fixture(scope="session")
def _database_template() -> Iterator[DatabaseConfig]:
    # One template per run, with the names unique, so two runs at once do not collide.
    try:
        template = test_databases.create_template(test_databases.unique_name("template"))
    except Unavailable:
        pytest.fail(test_databases.START_HINT)
    yield template
    test_databases.drop_database(template.name)


@pytest.fixture
def database(request: pytest.FixtureRequest) -> Iterator[DatabaseConfig]:
    """Return a database of its own for the test, with the schema of the programs."""
    _require_db_marker(request)
    # Requested only now, so a missing marker is reported before a missing test-db.
    template: DatabaseConfig = request.getfixturevalue("_database_template")
    copy = test_databases.create_database(
        test_databases.unique_name("test"), template=template.name
    )
    yield copy
    test_databases.drop_database(copy.name)


@pytest.fixture
def empty_database(request: pytest.FixtureRequest) -> Iterator[DatabaseConfig]:
    """Return a database of its own for the test, without any schema of the programs."""
    _require_db_marker(request)
    try:
        empty = test_databases.create_database(test_databases.unique_name("empty"))
    except Unavailable:
        pytest.fail(test_databases.START_HINT)
    yield empty
    test_databases.drop_database(empty.name)


@pytest.fixture
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove the variables EXPLORER_* of the developer, which a program would read."""
    for name in list(os.environ):
        if name.startswith("EXPLORER_"):
            monkeypatch.delenv(name)


def _require_db_marker(request: pytest.FixtureRequest) -> None:
    # Without the marker the test would run in a job that has no database.
    if request.node.get_closest_marker("db") is None:
        pytest.fail("a test that uses the database must be marked db")
