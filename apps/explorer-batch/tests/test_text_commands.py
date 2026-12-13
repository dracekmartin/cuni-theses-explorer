import sys
from pathlib import Path

import pytest

from explorer.db.connection import DatabaseConfig, connect
from explorer.testing.database import TEST_PASSWORD
from explorer.testing.fake_dspace import FakeDspace, fake_thesis, serve
from explorer_batch.cli import EXIT_CONFIGURATION, main

pytestmark = [pytest.mark.db, pytest.mark.usefixtures("clean_environment")]

_CHUNKING = 'name = "test"\nmax_chars = 100\n'


def _config(
    tmp_path: Path,
    database: DatabaseConfig,
    dspace: str,
    *,
    files: bool = True,
    chunking: str = _CHUNKING,
) -> Path:
    (tmp_path / "test.toml").write_text(chunking, encoding="utf-8")
    path = tmp_path / "deployment.toml"
    path.write_text(
        ('files = "files"\nchunkings = ["test.toml"]\n' if files else "") + "[database]\n"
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


def test_sync_extract_and_chunk_fill_the_chunks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: DatabaseConfig
) -> None:
    fake = FakeDspace([fake_thesis(number) for number in range(1, 4)])
    with serve(fake) as url:
        config = _config(tmp_path, database, url)
        assert _run(monkeypatch, config, "sync") == 0
        assert _run(monkeypatch, config, "extract") == 0
    assert _run(monkeypatch, config, "chunk") == 0
    with connect(database, TEST_PASSWORD) as connection:
        runs = connection.execute("SELECT command, outcome FROM catalog.runs ORDER BY id")
        assert runs.fetchall() == [("sync", "done"), ("extract", "done"), ("chunk", "done")]
        chunks = connection.execute(
            "SELECT thesis_id, text FROM chunks_test.chunks WHERE position = 0 ORDER BY thesis_id"
        ).fetchall()
    assert chunks == [
        (f"fake-{number:04d}", f"Text syntetické práce číslo {number}. Druhá věta textu.")
        for number in range(1, 4)
    ]


def test_chunk_makes_metadata_chunks_also_of_a_thesis_with_a_locked_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: DatabaseConfig
) -> None:
    fake = FakeDspace([fake_thesis(1), fake_thesis(2)])
    fake.lock_text("fake-0002")
    with serve(fake) as url:
        config = _config(tmp_path, database, url, chunking='name = "test"\nsource = "metadata"\n')
        assert _run(monkeypatch, config, "sync") == 0
    # No extract: metadata chunks come from the catalog alone.
    assert _run(monkeypatch, config, "chunk") == 0
    with connect(database, TEST_PASSWORD) as connection:
        chunks = connection.execute(
            "SELECT thesis_id, source, text FROM chunks_test.chunks ORDER BY thesis_id, position"
        ).fetchall()
    assert chunks == [
        (
            f"fake-{number:04d}",
            "metadata",
            f"Syntetická práce číslo {number}\nAbstrakt syntetické práce číslo {number}.",
        )
        for number in (1, 2)
    ]


@pytest.mark.parametrize("command", ["extract", "chunk"])
def test_command_without_its_configuration_exits_with_78(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    database: DatabaseConfig,
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    config = _config(tmp_path, database, "http://127.0.0.1:1", files=False)
    assert _run(monkeypatch, config, command) == EXIT_CONFIGURATION
    assert "names no folder in files" in capsys.readouterr().err
