import pytest

from explorer.catalog.runs import Outcome, finish_run, start_run
from explorer.db.connection import DatabaseConfig, connect
from explorer.domain import Unavailable
from explorer.testing.database import TEST_PASSWORD

pytestmark = pytest.mark.db


def _runs(database: DatabaseConfig) -> list[tuple[str, str | None, dict[str, int]]]:
    with connect(database, TEST_PASSWORD) as connection:
        return connection.execute(
            "SELECT command, outcome, counts FROM catalog.runs ORDER BY id"
        ).fetchall()


def test_run_records_its_end_with_the_outcome_and_the_counts(database: DatabaseConfig) -> None:
    with connect(database, TEST_PASSWORD) as connection:
        run = start_run(connection, "sync")
        assert _runs(database) == [("sync", None, {})]
        finish_run(connection, run, Outcome.DONE, {"pages": 3})
    assert _runs(database) == [("sync", "done", {"pages": 3})]


def test_second_run_of_a_command_in_progress_is_unavailable(database: DatabaseConfig) -> None:
    with (
        connect(database, TEST_PASSWORD) as first,
        connect(database, TEST_PASSWORD) as second,
    ):
        start_run(first, "sync")
        with pytest.raises(Unavailable, match="another run of sync"):
            start_run(second, "sync")
        start_run(second, "extract")


def test_finished_run_lets_the_next_one_start(database: DatabaseConfig) -> None:
    with (
        connect(database, TEST_PASSWORD) as first,
        connect(database, TEST_PASSWORD) as second,
    ):
        finish_run(first, start_run(first, "sync"), Outcome.STOPPED, {})
        start_run(second, "sync")


def test_run_whose_process_ended_is_closed_as_interrupted(database: DatabaseConfig) -> None:
    with connect(database, TEST_PASSWORD) as lost:
        start_run(lost, "sync")
    with connect(database, TEST_PASSWORD) as connection:
        start_run(connection, "sync")
    assert _runs(database) == [("sync", "interrupted", {}), ("sync", None, {})]
