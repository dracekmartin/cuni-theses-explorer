import sys
from pathlib import Path

import pytest

from explorer.db.connection import DatabaseConfig, connect
from explorer.db.locks import MIGRATION_LOCK
from explorer.db.migrations import load_migrations
from explorer.testing.database import TEST_PASSWORD
from explorer_batch.cli import EXIT_CONFIGURATION, EXIT_LATER, main

pytestmark = pytest.mark.usefixtures("clean_environment")


def _config_file(tmp_path: Path, database: DatabaseConfig) -> Path:
    path = tmp_path / "deployment.toml"
    path.write_text(
        "[database]\n"
        f'host = "{database.host}"\nport = {database.port}\n'
        f'name = "{database.name}"\nuser = "{database.user}"\n'
        f"connect_timeout_seconds = {database.connect_timeout_seconds}\n",
        encoding="utf-8",
    )
    return path


def _run(monkeypatch: pytest.MonkeyPatch, *args: str) -> object:
    monkeypatch.setattr(sys, "argv", ["explorer-batch", *args])
    with pytest.raises(SystemExit) as caught:
        main()
    return caught.value.code


def test_missing_configuration_exits_with_78(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(monkeypatch, "db", "migrate") == EXIT_CONFIGURATION
    assert "use --config or EXPLORER_CONFIG" in capsys.readouterr().err


def test_unknown_variable_exits_with_78(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("EXPLORER_DATABASE_PASSWORD", "x")
    monkeypatch.setenv("EXPLORER_DATABASE_PASWORD", "x")
    config = _config_file(tmp_path, DatabaseConfig(host="h", name="n", user="u"))
    assert _run(monkeypatch, "--config", str(config), "db", "migrate") == EXIT_CONFIGURATION


def test_wrong_call_exits_with_2(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _run(monkeypatch, "db", "no-such-command") == 2


def test_help_of_a_command_needs_no_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _run(monkeypatch, "db", "migrate", "--help") == 0
    assert _run(monkeypatch, "sync", "--help") == 0
    assert _run(monkeypatch, "index", "build", "--help") == 0


def test_full_sync_with_from_is_a_wrong_call(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _run(monkeypatch, "sync", "--full", "--from", "2026-11-01") == 2


def test_database_that_does_not_answer_exits_with_75(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("EXPLORER_DATABASE_PASSWORD", "x")
    nowhere = DatabaseConfig(
        host="127.0.0.1", port=1, name="n", user="u", connect_timeout_seconds=1
    )
    config = _config_file(tmp_path, nowhere)
    assert _run(monkeypatch, "--config", str(config), "db", "migrate") == EXIT_LATER


@pytest.mark.db
def test_migrate_applies_the_migrations_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    empty_database: DatabaseConfig,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("EXPLORER_DATABASE_PASSWORD", TEST_PASSWORD.get_secret_value())
    monkeypatch.setenv("EXPLORER_CONFIG", str(_config_file(tmp_path, empty_database)))
    assert _run(monkeypatch, "db", "migrate") == 0
    assert _run(monkeypatch, "db", "migrate") == 0
    out = capsys.readouterr().out
    assert f"applied {len(load_migrations())} migration(s)" in out
    assert "applied 0 migration(s)" in out


@pytest.mark.db
def test_second_migrate_at_the_same_time_exits_with_75(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, empty_database: DatabaseConfig
) -> None:
    monkeypatch.setenv("EXPLORER_DATABASE_PASSWORD", TEST_PASSWORD.get_secret_value())
    config = _config_file(tmp_path, empty_database)
    with connect(empty_database, TEST_PASSWORD) as other:
        other.execute("SELECT pg_advisory_lock(%s)", (MIGRATION_LOCK,))
        assert _run(monkeypatch, "--config", str(config), "db", "migrate") == EXIT_LATER


@pytest.mark.db
def test_wrong_password_exits_with_78(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: DatabaseConfig
) -> None:
    monkeypatch.setenv("EXPLORER_DATABASE_PASSWORD", "wrong")
    config = _config_file(tmp_path, database)
    assert _run(monkeypatch, "--config", str(config), "db", "migrate") == EXIT_CONFIGURATION
