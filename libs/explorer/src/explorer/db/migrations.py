"""Migrations of the fixed schemas: SQL files applied in order, each once.

The schemas `chunks_<chunking>` and `index_<build>` are made by their single writer, not here.
"""

import hashlib
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.resources import files
from importlib.resources.abc import Traversable

from psycopg import Connection, OperationalError
from psycopg.rows import TupleRow

from explorer.domain import ConfigurationError, Unavailable

_logger = logging.getLogger(__name__)
_FILE = re.compile(r"(\d{4})-([a-z0-9-]+)\.sql")
# Any number that no other code of the project uses as an advisory lock.
_LOCK = 4_242_001
# SQLSTATE of conflicts with other sessions, which pass. Other errors of the SQL repeat.
_PASSING = ("40", "55P03")


@dataclass(frozen=True, slots=True)
class Migration:
    """One SQL file, numbered from 1 without gaps."""

    version: int
    name: str
    sql: str
    checksum: str


def load_migrations(folder: Traversable | None = None) -> tuple[Migration, ...]:
    """Return the migrations of a folder, by default those of the project, in order."""
    if folder is None:
        folder = files("explorer.db") / "sql"
    found: list[Migration] = []
    for path in folder.iterdir():
        match = _FILE.fullmatch(path.name)
        if match is None:
            raise ValueError(f"not a migration, name it NNNN-name.sql: {path.name}")
        content = path.read_bytes()
        checksum = hashlib.sha256(content).hexdigest()
        found.append(Migration(int(match[1]), match[2], content.decode("utf-8"), checksum))
    found.sort(key=lambda migration: migration.version)
    for expected, migration in enumerate(found, start=1):
        if migration.version != expected:
            raise ValueError(f"migration {expected:04d} is missing or doubled")
    return tuple(found)


def migrate(
    connection: Connection[TupleRow], migrations: Sequence[Migration] | None = None
) -> list[Migration]:
    """Apply the migrations that the database lacks and return them.

    Each migration runs in a transaction of its own. A second run at the same time, a lost
    connection, or a lock or a conflict with another session raises Unavailable. A migration
    changed after it was applied, or a database newer than the migrations of this program,
    raises ConfigurationError. Any other error of the SQL is raised as it is.
    """
    migrations = load_migrations() if migrations is None else migrations
    try:
        return _apply_locked(connection, migrations)
    except OperationalError as err:
        if not connection.broken and not (err.sqlstate or "").startswith(_PASSING):
            raise
        raise Unavailable(f"migrations stopped: {err}") from err


def _apply_locked(
    connection: Connection[TupleRow], migrations: Sequence[Migration]
) -> list[Migration]:
    locked = connection.execute("SELECT pg_try_advisory_lock(%s)", (_LOCK,)).fetchone()
    if locked is None or not locked[0]:
        raise Unavailable("another run applies migrations")
    try:
        return _apply(connection, migrations)
    finally:
        # A lost session releases its locks by itself, and a second error would hide the first.
        if not connection.broken:
            connection.execute("SELECT pg_advisory_unlock(%s)", (_LOCK,))


def _apply(connection: Connection[TupleRow], migrations: Sequence[Migration]) -> list[Migration]:
    connection.execute(
        "CREATE TABLE IF NOT EXISTS public.explorer_migrations ("
        " version integer PRIMARY KEY, name text NOT NULL, checksum text NOT NULL,"
        " applied_at timestamptz NOT NULL DEFAULT now())"
    )
    rows = connection.execute("SELECT version, checksum FROM public.explorer_migrations")
    applied: dict[int, str] = dict(rows.fetchall())
    # An older program would run against tables it does not know.
    if unknown := set(applied) - {migration.version for migration in migrations}:
        raise ConfigurationError(
            f"the database has migration {max(unknown):04d}, newer than this program"
        )
    for migration in migrations:
        if migration.version in applied and applied[migration.version] != migration.checksum:
            raise ConfigurationError(
                f"migration {migration.version:04d} changed after it was applied, add a new one"
            )
    done: list[Migration] = []
    for migration in migrations:
        if migration.version in applied:
            continue
        with connection.transaction():
            # The limit of the connection fits a request, a migration may run much longer.
            connection.execute("SET LOCAL statement_timeout = 0")
            # Bytes, because the SQL comes from a file of the package and is not a literal.
            connection.execute(migration.sql.encode())
            connection.execute(
                "INSERT INTO public.explorer_migrations (version, name, checksum)"
                " VALUES (%s, %s, %s)",
                (migration.version, migration.name, migration.checksum),
            )
        _logger.info("applied migration %04d %s", migration.version, migration.name)
        done.append(migration)
    return done
