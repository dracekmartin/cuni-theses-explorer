"""Connections to PostgreSQL, the boundary module of the database."""

import os
from collections.abc import Generator
from contextlib import contextmanager

from psycopg import Connection, OperationalError
from psycopg.conninfo import make_conninfo
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool, PoolClosed, PoolTimeout
from pydantic import Field, SecretStr

from explorer.config import ConfigModel
from explorer.domain import ConfigurationError, ExplorerError, Unavailable

# Variables of libpq that would send the connection elsewhere than the configuration says.
_REDIRECTING = ("PGHOSTADDR", "PGSERVICE")
# libpq gives a refused login no SQLSTATE, only the message of the server, which our image
# writes in English.
_REFUSED = (
    "authentication failed",
    "pg_hba.conf",
    "permission denied for database",
    "does not exist",
)
# SQLSTATE of conflicts with other sessions, which pass: serialization failures and
# deadlocks (40), and a lock that did not come in time (55P03).
_PASSING = ("40", "55P03")
# SQLSTATE of a statement that the database canceled, after `statement_timeout` or on
# request. It passes too: the statement itself was valid, and a later run can find the
# database with less load or without the cancel.
_CANCELED = "57014"

type DatabaseConnection = Connection[TupleRow]
"""A connection that `connect` returns, for code outside the core that does not import psycopg."""


class DatabaseConfig(ConfigModel):
    """The table `[database]` of a deployment file.

    It says where the database is, and sets the timeouts and the pool of the connections and
    the limits of index builds. The password comes from the environment, never from a file.
    """

    # libpq would fill an empty value from the environment or its own defaults.
    host: str = Field(min_length=1)
    port: int = Field(default=5432, ge=1, le=65535)
    name: str = Field(min_length=1)
    user: str = Field(min_length=1)
    connect_timeout_seconds: int = Field(default=10, ge=1)
    # A thread of a request cannot be stopped from outside, the database stops the query.
    # Below a millisecond the limit rounds to none, and PostgreSQL refuses over 24 days.
    statement_timeout_seconds: float = Field(default=30, ge=0.001, le=86_400, allow_inf_nan=False)
    pool_size: int = Field(default=4, ge=1)
    # `maintenance_work_mem` in MB and `max_parallel_maintenance_workers` for the indexes
    # that `explorer-batch index build` creates, None for the setting of the server. They
    # depend on the machine of the database, such as the shared memory that Docker gives
    # a parallel build, so the deployment names them and the index spec does not. The upper
    # bounds are those of PostgreSQL, which would refuse a larger value only at run time.
    index_build_memory_mb: int | None = Field(default=None, ge=1, le=2_097_151)
    index_build_workers: int | None = Field(default=None, ge=0, le=1024)


def connect(database: DatabaseConfig, password: SecretStr) -> Connection[TupleRow]:
    """Return a connection in autocommit mode, so that each unit of work opens its transaction."""
    _refuse_redirecting_variables()
    try:
        return Connection.connect(
            _address(database), password=password.get_secret_value(), autocommit=True
        )
    except OperationalError as err:
        raise _failure(database, err) from err


def set_index_build_limits(connection: Connection[TupleRow], database: DatabaseConfig) -> None:
    """Give the indexes that `connection` creates the memory and workers of `database`.

    The settings hold until the session ends, and a field that is None keeps the setting of
    the server.
    """
    settings = (
        ("maintenance_work_mem", database.index_build_memory_mb, "MB"),
        ("max_parallel_maintenance_workers", database.index_build_workers, ""),
    )
    with passing_failures(connection, "cannot set the limits of an index build"):
        for name, value, unit in settings:
            if value is not None:
                connection.execute("SELECT set_config(%s, %s, false)", (name, f"{value}{unit}"))


def open_pool(
    database: DatabaseConfig, password: SecretStr
) -> ConnectionPool[Connection[TupleRow]]:
    """Return an open pool of connections in autocommit mode, once its first connection works."""
    # The pool only retries in the background, a single connection tells why it fails.
    connect(database, password).close()
    pool = ConnectionPool(
        _address(database),
        connection_class=Connection[TupleRow],
        kwargs={"autocommit": True, "password": password.get_secret_value()},
        min_size=1,
        max_size=database.pool_size,
        open=False,
    )
    try:
        pool.open(wait=True, timeout=database.connect_timeout_seconds)
    except PoolTimeout as err:
        pool.close()
        raise Unavailable(f"{_where(database)} does not answer") from err
    return pool


@contextmanager
def passing_failures(connection: Connection[TupleRow], what: str) -> Generator[None]:
    """Turn a lost connection, a lock, a conflict or a canceled statement into Unavailable.

    A canceled statement gives the reason of the database, such as `canceling statement due
    to statement timeout`, so that a query that is always slow shows in the log. Other errors
    of the database stay as they are, because a later run would repeat them.
    """
    try:
        yield
    except OperationalError as err:
        state = err.sqlstate or ""
        if not connection.broken and not state.startswith(_PASSING) and state != _CANCELED:
            raise
        # Only the primary message, which holds no values of the statement. The context that
        # `str(err)` adds can quote a statement inside a function with its values.
        reason = err.diag.message_primary or str(err)
        raise Unavailable(f"{what}: {reason}") from err


@contextmanager
def borrow_connection(
    pool: ConnectionPool[Connection[TupleRow]], what: str
) -> Generator[Connection[TupleRow]]:
    """Lend a connection of `pool` and take it back afterwards.

    A pool without a free connection within its timeout, or a closed pool, raises
    Unavailable, and so does everything that `passing_failures` turns into it. A unit of work
    still opens its own transaction.
    """
    try:
        with pool.connection() as connection, passing_failures(connection, what):
            yield connection
    except PoolTimeout as err:
        raise Unavailable(f"{what}: no free connection to the database") from err
    except PoolClosed as err:
        raise Unavailable(f"{what}: {err}") from err


def _refuse_redirecting_variables() -> None:
    if found := [name for name in _REDIRECTING if os.environ.get(name)]:
        raise ConfigurationError(f"unset {', '.join(found)}, it would redirect the database")


def _failure(database: DatabaseConfig, err: OperationalError) -> ExplorerError:
    # The message of libpq names the host, the port and the user, never the password.
    reason = str(err)
    if any(text in reason for text in _REFUSED):
        return ConfigurationError(f"{_where(database)} refused the connection: {reason}")
    return Unavailable(f"{_where(database)} does not answer: {reason}")


def _where(database: DatabaseConfig) -> str:
    return f"database {database.name} on {database.host}:{database.port}"


def _address(database: DatabaseConfig) -> str:
    # Every setting that decides the target is passed, libpq would take the rest from
    # PGHOST and similar variables. The password stays out of the address.
    timeout_ms = round(database.statement_timeout_seconds * 1000)
    return make_conninfo(
        host=database.host,
        port=database.port,
        dbname=database.name,
        user=database.user,
        connect_timeout=database.connect_timeout_seconds,
        options=f"-c statement_timeout={timeout_ms}",
        application_name="explorer",
    )
