import socket
import sys
from collections.abc import Generator
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.testclient import TestClient

from explorer.db.connection import DatabaseConfig
from explorer.deployment import Deployment
from explorer.registry import Registry
from explorer.stopping import EXIT_LATER
from explorer.testing.corpus import SyntheticCorpus
from explorer.testing.corpus_setup import write_corpus_setup
from explorer.testing.database import TEST_PASSWORD
from explorer_api import cli
from explorer_api.app import SearchResponse
from explorer_api.cli import EXIT_CONFIGURATION, main
from explorer_api.start import open_app

pytestmark = pytest.mark.usefixtures("clean_environment", "clean_logging")

_DEFAULT_SETUP = Path(__file__).parents[3] / "config" / "setups" / "bge-m3-dense.toml"
_QUERY = {"q": "sluneční energie v bateriích"}
# Nothing listens on port 1, so a connection is refused at once.
_NOWHERE = DatabaseConfig(host="127.0.0.1", port=1, name="n", user="u", connect_timeout_seconds=1)


def _config_file(tmp_path: Path, database: DatabaseConfig, setup: Path | None) -> Path:
    path = tmp_path / "deployment.toml"
    path.write_text(
        ("" if setup is None else f'default_setup = "{setup.as_posix()}"\n') + "[database]\n"
        f'host = "{database.host}"\nport = {database.port}\n'
        f'name = "{database.name}"\nuser = "{database.user}"\n'
        f"connect_timeout_seconds = {database.connect_timeout_seconds}\n"
        "[dspace]\n"
        'url = "https://dspace.fake.test"\n',
        encoding="utf-8",
    )
    return path


def _run(monkeypatch: pytest.MonkeyPatch, *args: str) -> object:
    monkeypatch.setenv("EXPLORER_DATABASE_PASSWORD", TEST_PASSWORD.get_secret_value())
    monkeypatch.setattr(sys, "argv", ["explorer-api", *args])
    with pytest.raises(SystemExit) as caught:
        main()
    return caught.value.code


@pytest.fixture
def corpus(database: DatabaseConfig, tmp_path: Path) -> SyntheticCorpus:
    corpus = SyntheticCorpus(database, tmp_path / "files")
    corpus.update()
    return corpus


def test_missing_configuration_exits_with_78(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(monkeypatch, "serve") == EXIT_CONFIGURATION
    assert "use --config or EXPLORER_CONFIG" in capsys.readouterr().err


def test_database_that_does_not_answer_exits_with_75(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = _config_file(tmp_path, _NOWHERE, _DEFAULT_SETUP)
    assert _run(monkeypatch, "serve", "--config", str(config)) == EXIT_LATER


def test_deployment_without_a_setup_exits_with_78_also_when_the_database_does_not_answer(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    config = _config_file(tmp_path, _NOWHERE, None)
    assert _run(monkeypatch, "serve", "--config", str(config)) == EXIT_CONFIGURATION
    assert "names no setup in default_setup" in capsys.readouterr().err


def test_port_that_another_process_holds_exits_with_78(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    @contextmanager
    def open_empty_app(_deployment: Deployment, _registry: Registry) -> Generator[FastAPI]:
        yield FastAPI()

    monkeypatch.setattr(cli, "open_app", open_empty_app)
    config = _config_file(tmp_path, _NOWHERE, _DEFAULT_SETUP)
    with socket.socket() as holder:
        holder.bind(("127.0.0.1", 0))
        holder.listen()
        port = str(holder.getsockname()[1])
        assert _run(monkeypatch, "serve", "--config", str(config), "--port", port) == (
            EXIT_CONFIGURATION
        )
    assert f"uvicorn cannot listen on 127.0.0.1:{port}" in capsys.readouterr().err


@pytest.mark.db
def test_database_without_the_schema_exits_with_78(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    empty_database: DatabaseConfig,
) -> None:
    config = _config_file(tmp_path, empty_database, _DEFAULT_SETUP)
    assert _run(monkeypatch, "serve", "--config", str(config)) == EXIT_CONFIGURATION
    assert "lacks migration 0001" in capsys.readouterr().err


@pytest.mark.db
def test_setup_whose_index_has_no_build_exits_with_78(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    database: DatabaseConfig,
) -> None:
    config = _config_file(tmp_path, database, _DEFAULT_SETUP)
    assert _run(monkeypatch, "serve", "--config", str(config)) == EXIT_CONFIGURATION
    assert "has no finished build" in capsys.readouterr().err


@pytest.mark.db
def test_setup_with_a_fake_model_exits_with_78(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    corpus: SyntheticCorpus,
) -> None:
    config = _config_file(tmp_path, corpus.database, write_corpus_setup(tmp_path))
    assert _run(monkeypatch, "serve", "--config", str(config)) == EXIT_CONFIGURATION
    assert "uses fake parts, which the API does not serve: embed.fake-hash.v1" in (
        capsys.readouterr().err
    )


@pytest.mark.db
def test_serve_runs_an_app_that_links_the_theses_to_the_dspace_of_the_deployment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, corpus: SyntheticCorpus
) -> None:
    # The synthetic corpus has only the fake encoder, which serve refuses otherwise.
    monkeypatch.setattr(cli, "open_app", partial(open_app, allow_fake_parts=True))
    runs: list[tuple[FastAPI, dict[str, object], SearchResponse]] = []

    def run(application: FastAPI, **options: object) -> None:
        # Searches while the pool of the application is open, as a client would.
        with TestClient(application) as client:
            answer = client.get("/v1/search", params=_QUERY)
        runs.append((application, options, SearchResponse.model_validate_json(answer.text)))

    monkeypatch.setattr(uvicorn, "run", run)
    config = _config_file(tmp_path, corpus.database, write_corpus_setup(tmp_path))
    assert _run(monkeypatch, "serve", "--config", str(config), "--port", "8123") == 0
    [(application, options, answer)] = runs
    # The pool closed once uvicorn returned.
    with TestClient(application, raise_server_exceptions=False) as client:
        assert client.get("/v1/search", params=_QUERY).status_code == 503
    assert options == {"host": "127.0.0.1", "port": 8123, "log_config": None, "access_log": False}
    best = answer.theses[0]
    assert best.thesis_id == "fake-0001"
    assert best.title == "Ukládání sluneční energie v rodinných domech"
    assert best.dspace_url == "https://dspace.fake.test/handle/fake-0001"
