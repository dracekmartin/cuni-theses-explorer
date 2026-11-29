"""Databases for tests in the service test-db of Compose, a copy of a template for each test."""

import secrets

from psycopg import sql
from pydantic import SecretStr

from explorer.db.connection import DatabaseConfig, connect
from explorer.db.migrations import migrate

# The values of the service test-db in compose.yaml, which keeps its data in memory only.
TEST_DATABASE = DatabaseConfig(
    host="127.0.0.1", port=5433, name="explorer", user="explorer", connect_timeout_seconds=3
)
TEST_PASSWORD = SecretStr("explorer")
START_HINT = "the database for tests does not run, start it: docker compose up --wait test-db"


def unique_name(prefix: str) -> str:
    """Return a name of a database that no other run of the tests uses at the same time."""
    return f"{prefix}_{secrets.token_hex(6)}"


def create_database(name: str, template: str | None = None) -> DatabaseConfig:
    """Create an empty database, or a copy of a template, and return where it is."""
    statement = sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name))
    if template is not None:
        statement = sql.SQL("CREATE DATABASE {} TEMPLATE {}").format(
            sql.Identifier(name), sql.Identifier(template)
        )
    with connect(TEST_DATABASE, TEST_PASSWORD) as admin:
        admin.execute(statement)
    return TEST_DATABASE.model_copy(update={"name": name})


def create_template(name: str) -> DatabaseConfig:
    """Create a database with the schema that the programs get from their migrations."""
    template = create_database(name)
    try:
        # The connection closes before any copy, PostgreSQL copies only a template nobody uses.
        with connect(template, TEST_PASSWORD) as connection:
            migrate(connection)
    except BaseException:
        drop_database(name)
        raise
    return template


def drop_database(name: str) -> None:
    """Drop a database, also when a test left a connection to it open."""
    statement = sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name))
    with connect(TEST_DATABASE, TEST_PASSWORD) as admin:
        admin.execute(statement)
