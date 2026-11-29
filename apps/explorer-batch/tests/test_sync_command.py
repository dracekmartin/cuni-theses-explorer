import sys
from pathlib import Path

import pytest

from explorer.catalog.runs import start_run
from explorer.db.connection import DatabaseConfig, connect
from explorer.testing.database import TEST_PASSWORD
from explorer.testing.fake_dspace import FakeDspace, fake_thesis, serve
from explorer_batch.cli import EXIT_CONFIGURATION, EXIT_LATER, main

pytestmark = [pytest.mark.db, pytest.mark.usefixtures("clean_environment")]


def _config(tmp_path: Path, database: DatabaseConfig, dspace: str, *scope: str) -> Path:
    (tmp_path / "scope.txt").write_text("\n".join(scope) + "\n", encoding="utf-8")
    path = tmp_path / "deployment.toml"
    path.write_text(
        ('scope = "scope.txt"\n' if scope else "") + "[database]\n"
        f'host = "{database.host}"\nport = {database.port}\n'
        f'name = "{database.name}"\nuser = "{database.user}"\n'
        "[dspace]\n"
        f'url = "{dspace}"\n'
        "requests_per_second = 100\nattempts = 1\nfirst_wait_seconds = 0\n",
        encoding="utf-8",
    )
    return path


def _run(monkeypatch: pytest.MonkeyPatch, config: Path, *args: str) -> object:
    monkeypatch.setenv("EXPLORER_DATABASE_PASSWORD", TEST_PASSWORD.get_secret_value())
    monkeypatch.setattr(sys, "argv", ["explorer-batch", "--config", str(config), *args])
    with pytest.raises(SystemExit) as caught:
        main()
    return caught.value.code


def _runs(database: DatabaseConfig) -> list[tuple[str, str | None]]:
    with connect(database, TEST_PASSWORD) as connection:
        return connection.execute(
            "SELECT command, outcome FROM catalog.runs ORDER BY id"
        ).fetchall()


def test_sync_reads_dspace_and_records_its_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    database: DatabaseConfig,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = FakeDspace([fake_thesis(number) for number in range(1, 4)])
    with serve(fake) as url:
        config = _config(tmp_path, database, url, "fake-0002")
        assert _run(monkeypatch, config, "sync") == 0
        assert _run(monkeypatch, config, "sync", "--full") == 0
    assert "sync: done" in capsys.readouterr().out
    assert _runs(database) == [("sync", "done"), ("sync", "done")]
    with connect(database, TEST_PASSWORD) as connection:
        theses = connection.execute("SELECT count(*) FROM catalog.theses").fetchone()
    assert theses == (3,)
    # The full run checks the page of the one thesis in scope.
    assert [r.url.path for r in fake.requests if r.url.path.startswith("/handle/")] == [
        "/handle/fake-0002"
    ]


def test_sync_on_a_database_without_the_migrations_exits_with_78(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    empty_database: DatabaseConfig,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = _config(tmp_path, empty_database, "http://127.0.0.1:1")
    assert _run(monkeypatch, config, "sync") == EXIT_CONFIGURATION
    assert "explorer-batch db migrate" in capsys.readouterr().err


def test_sync_while_another_run_is_in_progress_exits_with_75(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: DatabaseConfig
) -> None:
    config = _config(tmp_path, database, "http://127.0.0.1:1")
    with connect(database, TEST_PASSWORD) as other:
        start_run(other, "sync")
        assert _run(monkeypatch, config, "sync") == EXIT_LATER


def test_sync_without_dspace_exits_with_75_and_records_the_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: DatabaseConfig
) -> None:
    config = _config(tmp_path, database, "http://127.0.0.1:1")
    assert _run(monkeypatch, config, "sync") == EXIT_LATER
    assert _runs(database) == [("sync", "failed")]
