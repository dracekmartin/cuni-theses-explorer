import math
import threading

import pytest
from psycopg import sql
from psycopg_pool import ConnectionPool, PoolTimeout
from pydantic import SecretStr, ValidationError

from explorer.db.connection import (
    DatabaseConfig,
    borrow_connection,
    connect,
    open_pool,
    passing_failures,
    set_index_build_limits,
)
from explorer.domain import ConfigurationError, Unavailable
from explorer.testing.database import TEST_PASSWORD, unique_name

# Nothing listens on port 1, so the connection is refused at once.
_NOWHERE = DatabaseConfig(
    host="127.0.0.1", port=1, name="none", user="none", connect_timeout_seconds=1
)
# The password of the role that a test creates and drops.
_ROLE_PHRASE = "role-of-a-test"


def test_database_that_does_not_answer_is_unavailable() -> None:
    with pytest.raises(Unavailable, match="does not answer"):
        connect(_NOWHERE, TEST_PASSWORD)


def test_pool_without_a_database_is_unavailable() -> None:
    with pytest.raises(Unavailable, match="does not answer"):
        open_pool(_NOWHERE, TEST_PASSWORD)


@pytest.mark.db
def test_connection_has_autocommit_and_the_statement_timeout(database: DatabaseConfig) -> None:
    limited = database.model_copy(update={"statement_timeout_seconds": 1.5})
    with connect(limited, TEST_PASSWORD) as connection:
        timeout = connection.execute("SHOW statement_timeout").fetchone()
        assert connection.autocommit
    assert timeout == ("1500ms",)


@pytest.mark.db
def test_index_build_limits_hold_for_the_session_and_none_keeps_the_server_setting(
    database: DatabaseConfig,
) -> None:
    limited = database.model_copy(update={"index_build_memory_mb": 96, "index_build_workers": 0})
    shown = (
        "SELECT current_setting('maintenance_work_mem'),"
        " current_setting('max_parallel_maintenance_workers')"
    )
    with connect(database, TEST_PASSWORD) as connection:
        server = connection.execute(shown).fetchone()
        set_index_build_limits(connection, database)
        kept = connection.execute(shown).fetchone()
        set_index_build_limits(connection, limited)
        changed = connection.execute(shown).fetchone()
    assert kept == server
    assert changed == ("96MB", "0")


@pytest.mark.db
def test_pool_gives_connections_with_autocommit(database: DatabaseConfig) -> None:
    with open_pool(database, TEST_PASSWORD) as pool, pool.connection() as connection:
        assert connection.autocommit
        assert connection.execute("SELECT 1").fetchone() == (1,)


def test_variable_that_would_redirect_the_connection_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PGHOSTADDR", "127.0.0.1")
    with pytest.raises(ConfigurationError, match="unset PGHOSTADDR"):
        connect(_NOWHERE, TEST_PASSWORD)


@pytest.mark.parametrize("seconds", [0.0004, 3e6, math.inf, math.nan])
def test_timeout_out_of_range_is_refused(seconds: float) -> None:
    with pytest.raises(ValidationError, match="statement_timeout_seconds"):
        DatabaseConfig(host="h", name="n", user="u", statement_timeout_seconds=seconds)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("index_build_memory_mb", 0),
        ("index_build_memory_mb", 2_097_152),
        ("index_build_workers", -1),
        ("index_build_workers", 1025),
    ],
)
def test_index_build_limit_that_postgresql_refuses_is_refused_at_load(
    field: str, value: int
) -> None:
    with pytest.raises(ValidationError, match=field):
        DatabaseConfig.model_validate({"host": "h", "name": "n", "user": "u", field: value})


@pytest.mark.parametrize("field", ["host", "name", "user"])
def test_empty_part_of_the_address_is_refused(field: str) -> None:
    # libpq would fill an empty value from the environment or its own defaults.
    with pytest.raises(ValidationError, match=field):
        DatabaseConfig.model_validate({"host": "h", "name": "n", "user": "u", field: ""})


@pytest.mark.db
def test_user_without_the_right_to_connect_is_a_configuration_error(
    database: DatabaseConfig,
) -> None:
    role = unique_name("role")
    with connect(database, TEST_PASSWORD) as admin:
        admin.execute(
            sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(
                sql.Identifier(role), sql.Literal(_ROLE_PHRASE)
            )
        )
        admin.execute(
            sql.SQL("REVOKE CONNECT ON DATABASE {} FROM PUBLIC").format(
                sql.Identifier(database.name)
            )
        )
    try:
        with pytest.raises(ConfigurationError, match="refused the connection"):
            connect(database.model_copy(update={"user": role}), SecretStr(_ROLE_PHRASE))
    finally:
        with connect(database, TEST_PASSWORD) as admin:
            admin.execute(sql.SQL("DROP ROLE {}").format(sql.Identifier(role)))


@pytest.mark.db
def test_pool_that_does_not_fill_in_time_is_unavailable(
    database: DatabaseConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def time_out(*_args: object, **_kwargs: object) -> None:
        raise PoolTimeout

    monkeypatch.setattr(ConnectionPool, "open", time_out)
    with pytest.raises(Unavailable, match="does not answer"):
        open_pool(database, TEST_PASSWORD)


@pytest.mark.db
def test_wrong_password_is_a_configuration_error(database: DatabaseConfig) -> None:
    with pytest.raises(ConfigurationError, match="refused the connection"):
        connect(database, SecretStr("wrong"))


@pytest.mark.db
def test_missing_database_is_a_configuration_error(database: DatabaseConfig) -> None:
    missing = database.model_copy(update={"name": "explorer_no_such_database"})
    with pytest.raises(ConfigurationError, match="refused the connection"):
        connect(missing, TEST_PASSWORD)


@pytest.mark.db
def test_pool_keeps_the_password_out_of_its_address(database: DatabaseConfig) -> None:
    with open_pool(database, TEST_PASSWORD) as pool:
        assert isinstance(pool.conninfo, str)
        assert "password" not in pool.conninfo


@pytest.mark.db
def test_pool_without_a_free_connection_is_unavailable(
    database: DatabaseConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def busy(*_args: object, **_kwargs: object) -> None:
        raise PoolTimeout

    with open_pool(database, TEST_PASSWORD) as pool:
        monkeypatch.setattr(ConnectionPool, "connection", busy)
        with pytest.raises(Unavailable, match="no free connection"), borrow_connection(pool, "x"):
            pass


@pytest.mark.db
def test_closed_pool_is_unavailable(database: DatabaseConfig) -> None:
    pool = open_pool(database, TEST_PASSWORD)
    pool.close()
    with pytest.raises(Unavailable, match="closed"), borrow_connection(pool, "x"):
        pass


@pytest.mark.db
def test_statement_over_its_time_limit_is_unavailable_and_the_connection_stays(
    database: DatabaseConfig,
) -> None:
    slow = database.model_copy(update={"statement_timeout_seconds": 0.2})
    with connect(slow, TEST_PASSWORD) as connection:
        with (
            pytest.raises(Unavailable, match="statement timeout") as caught,
            passing_failures(connection, "test"),
        ):
            connection.execute("SELECT pg_sleep(2)")
        assert "CONTEXT" not in str(caught.value)
        assert connection.execute("SELECT 1").fetchone() == (1,)


@pytest.mark.db
def test_statement_canceled_on_request_is_unavailable(database: DatabaseConfig) -> None:
    with connect(database, TEST_PASSWORD) as connection:
        timer = threading.Timer(0.3, connection.cancel_safe)
        timer.start()
        with (
            pytest.raises(Unavailable, match="user request"),
            passing_failures(connection, "test"),
        ):
            connection.execute("SELECT pg_sleep(5)")
        timer.join()
