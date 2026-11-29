import sys
from pathlib import Path

import pytest

from explorer.db.connection import DatabaseConfig, connect
from explorer.testing.database import TEST_PASSWORD
from explorer.testing.fake_dspace import FakeDspace, fake_thesis, serve
from explorer.texts.storage import TextStorage
from explorer_batch.cli import EXIT_CONFIGURATION, main

pytestmark = [pytest.mark.db, pytest.mark.usefixtures("clean_environment")]


def _config(tmp_path: Path, database: DatabaseConfig, dspace: str, *, files: bool = True) -> Path:
    path = tmp_path / "deployment.toml"
    path.write_text(
        ('files = "files"\n' if files else "") + "[database]\n"
        f'host = "{database.host}"\nport = {database.port}\n'
        f'name = "{database.name}"\nuser = "{database.user}"\n'
        f'[dspace]\nurl = "{dspace}"\nrequests_per_second = 100\n',
        encoding="utf-8",
    )
    return path


def _run(monkeypatch: pytest.MonkeyPatch, config: Path, *args: str) -> object:
    monkeypatch.setenv("EXPLORER_DATABASE_PASSWORD", TEST_PASSWORD.get_secret_value())
    monkeypatch.setattr(sys, "argv", ["explorer-batch", "--config", str(config), *args])
    with pytest.raises(SystemExit) as caught:
        main()
    return caught.value.code


def test_sync_and_extract_store_the_texts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: DatabaseConfig
) -> None:
    fake = FakeDspace([fake_thesis(number) for number in range(1, 4)])
    with serve(fake) as url:
        config = _config(tmp_path, database, url)
        assert _run(monkeypatch, config, "sync") == 0
        assert _run(monkeypatch, config, "extract") == 0
    with connect(database, TEST_PASSWORD) as connection:
        runs = connection.execute("SELECT command, outcome FROM catalog.runs ORDER BY id")
        assert runs.fetchall() == [("sync", "done"), ("extract", "done")]
    storage = TextStorage(tmp_path / "files")
    stored = sorted(storage.stored())
    assert [thesis_id for thesis_id, _ in stored] == [
        f"fake-{number:04d}" for number in range(1, 4)
    ]
    assert [storage.read(*key) for key in stored] == [
        f"Text syntetické práce číslo {number}. Druhá věta textu." for number in range(1, 4)
    ]


def test_extract_without_its_configuration_exits_with_78(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    database: DatabaseConfig,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = _config(tmp_path, database, "http://127.0.0.1:1", files=False)
    assert _run(monkeypatch, config, "extract") == EXIT_CONFIGURATION
    assert "names no folder in files" in capsys.readouterr().err
