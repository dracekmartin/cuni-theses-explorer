import hashlib
from pathlib import Path

import pytest
from psycopg import errors

from explorer.db.connection import DatabaseConfig, connect
from explorer.db.locks import MIGRATION_LOCK
from explorer.db.migrations import Migration, check_schema, load_migrations, migrate
from explorer.domain import ConfigurationError, Unavailable
from explorer.testing.database import TEST_PASSWORD


def _migration(version: int, sql: str) -> Migration:
    return Migration(version, f"step-{version}", sql, hashlib.sha256(sql.encode()).hexdigest())


def _schemas(database: DatabaseConfig) -> set[str]:
    with connect(database, TEST_PASSWORD) as connection:
        rows = connection.execute("SELECT nspname FROM pg_namespace").fetchall()
    return {row[0] for row in rows}


def test_project_migrations_are_numbered_from_one() -> None:
    migrations = load_migrations()
    assert [m.version for m in migrations] == list(range(1, len(migrations) + 1))
    assert migrations[0].name == "catalog"


def test_folder_with_a_gap_is_refused(tmp_path: Path) -> None:
    (tmp_path / "0001-first.sql").write_text("SELECT 1;", encoding="utf-8")
    (tmp_path / "0003-third.sql").write_text("SELECT 1;", encoding="utf-8")
    with pytest.raises(ValueError, match="0002 is missing"):
        load_migrations(tmp_path)


def test_file_with_another_name_is_refused(tmp_path: Path) -> None:
    (tmp_path / "first.sql").write_text("SELECT 1;", encoding="utf-8")
    with pytest.raises(ValueError, match=r"NNNN-name.sql"):
        load_migrations(tmp_path)


@pytest.mark.db
def test_migrations_are_applied_once(empty_database: DatabaseConfig) -> None:
    with connect(empty_database, TEST_PASSWORD) as connection:
        first = migrate(connection)
        second = migrate(connection)
    assert [m.version for m in first] == [m.version for m in load_migrations()]
    assert second == []
    assert "catalog" in _schemas(empty_database)


@pytest.mark.db
def test_migration_changed_after_it_was_applied_is_refused(
    empty_database: DatabaseConfig,
) -> None:
    with connect(empty_database, TEST_PASSWORD) as connection:
        migrate(connection, [_migration(1, "CREATE SCHEMA one;")])
        with pytest.raises(ConfigurationError, match="0001 changed"):
            migrate(connection, [_migration(1, "CREATE SCHEMA uno;")])


@pytest.mark.db
def test_failed_migration_leaves_no_trace(empty_database: DatabaseConfig) -> None:
    migrations = [_migration(1, "CREATE SCHEMA one;"), _migration(2, "CREATE SCHEMA two; SELEC 1;")]
    with connect(empty_database, TEST_PASSWORD) as connection:
        with pytest.raises(errors.SyntaxError):
            migrate(connection, migrations)
        applied = connection.execute("SELECT version FROM public.explorer_migrations").fetchall()
    assert applied == [(1,)]
    assert "one" in _schemas(empty_database)
    assert "two" not in _schemas(empty_database)


@pytest.mark.db
def test_second_run_at_the_same_time_is_unavailable(empty_database: DatabaseConfig) -> None:
    with (
        connect(empty_database, TEST_PASSWORD) as other,
        connect(empty_database, TEST_PASSWORD) as connection,
    ):
        other.execute("SELECT pg_advisory_lock(%s)", (MIGRATION_LOCK,))
        with pytest.raises(Unavailable, match="another run"):
            migrate(connection)


@pytest.mark.db
def test_template_of_the_tests_has_the_schema_of_the_programs(database: DatabaseConfig) -> None:
    assert "catalog" in _schemas(database)
    with connect(database, TEST_PASSWORD) as connection:
        assert migrate(connection) == []


@pytest.mark.db
def test_migration_may_run_longer_than_the_statement_timeout(
    empty_database: DatabaseConfig,
) -> None:
    limited = empty_database.model_copy(update={"statement_timeout_seconds": 0.2})
    with connect(limited, TEST_PASSWORD) as connection:
        assert len(migrate(connection, [_migration(1, "SELECT pg_sleep(0.5);")])) == 1


@pytest.mark.db
def test_database_newer_than_the_program_is_refused(empty_database: DatabaseConfig) -> None:
    one, two = _migration(1, "CREATE SCHEMA one;"), _migration(2, "CREATE SCHEMA two;")
    with connect(empty_database, TEST_PASSWORD) as connection:
        migrate(connection, [one, two])
        with pytest.raises(ConfigurationError, match="migration 0002, newer than this program"):
            migrate(connection, [one])


@pytest.mark.db
def test_connection_lost_during_a_migration_is_unavailable(
    empty_database: DatabaseConfig,
) -> None:
    lost = _migration(1, "SELECT pg_terminate_backend(pg_backend_pid());")
    with connect(empty_database, TEST_PASSWORD) as connection:
        with pytest.raises(Unavailable, match="migrations stopped"):
            migrate(connection, [lost])
        assert connection.broken


@pytest.mark.db
def test_lock_held_by_another_session_is_unavailable(empty_database: DatabaseConfig) -> None:
    table = _migration(1, "CREATE TABLE item (id integer);")
    column = _migration(
        2, "SET LOCAL lock_timeout = '100ms'; ALTER TABLE item ADD COLUMN name text;"
    )
    with (
        connect(empty_database, TEST_PASSWORD) as other,
        connect(empty_database, TEST_PASSWORD) as connection,
    ):
        migrate(connection, [table])
        with other.transaction():
            other.execute("LOCK TABLE item")
            with pytest.raises(Unavailable, match="lock timeout"):
                migrate(connection, [table, column])


@pytest.mark.db
def test_check_passes_on_a_database_with_every_migration(database: DatabaseConfig) -> None:
    with connect(database, TEST_PASSWORD) as connection:
        check_schema(connection)


@pytest.mark.db
def test_check_names_the_missing_migration_and_changes_nothing(
    empty_database: DatabaseConfig,
) -> None:
    with connect(empty_database, TEST_PASSWORD) as connection:
        with pytest.raises(ConfigurationError, match=r"lacks migration 0001.*db migrate"):
            check_schema(connection)
        table = connection.execute("SELECT to_regclass('public.explorer_migrations')")
        assert table.fetchone() == (None,)


@pytest.mark.db
def test_check_refuses_a_missing_later_migration(empty_database: DatabaseConfig) -> None:
    one, two = _migration(1, "CREATE SCHEMA one;"), _migration(2, "CREATE SCHEMA two;")
    with connect(empty_database, TEST_PASSWORD) as connection:
        migrate(connection, [one])
        with pytest.raises(ConfigurationError, match="lacks migration 0002"):
            check_schema(connection, [one, two])


@pytest.mark.db
def test_check_refuses_a_changed_and_a_newer_migration(empty_database: DatabaseConfig) -> None:
    one, two = _migration(1, "CREATE SCHEMA one;"), _migration(2, "CREATE SCHEMA two;")
    with connect(empty_database, TEST_PASSWORD) as connection:
        migrate(connection, [one, two])
        with pytest.raises(ConfigurationError, match="0001 changed"):
            check_schema(connection, [_migration(1, "CREATE SCHEMA uno;"), two])
        with pytest.raises(ConfigurationError, match="newer than this program"):
            check_schema(connection, [one])


@pytest.mark.db
def test_error_that_every_run_repeats_is_not_unavailable(empty_database: DatabaseConfig) -> None:
    enum = _migration(1, "CREATE TYPE level AS ENUM ('low');")
    unsafe = _migration(2, "ALTER TYPE level ADD VALUE 'high'; SELECT 'high'::level;")
    with connect(empty_database, TEST_PASSWORD) as connection:
        with pytest.raises(errors.UnsafeNewEnumValueUsage):
            migrate(connection, [enum, unsafe])
        assert not connection.broken
