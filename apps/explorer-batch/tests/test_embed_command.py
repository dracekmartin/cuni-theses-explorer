import sys
from pathlib import Path

import pytest

from explorer.cluster_jobs.shards import read_export_manifest
from explorer.config import ConfigModel
from explorer.db.connection import DatabaseConfig, connect
from explorer.models.embedding import EncoderSpec
from explorer.testing.corpus import corpus_thesis, fill_chunks
from explorer.testing.database import TEST_PASSWORD
from explorer.testing.fake_dspace import FakeDspace
from explorer_batch import embed
from explorer_batch.cli import EXIT_CONFIGURATION, main

pytestmark = pytest.mark.usefixtures("clean_environment")

_SPEC = """\
name = "chunks.fake"
builder = "index.dense.v1"
chunking = "corpus"

[encoder]
name = "embed.fake-hash.v1"
dimension = 16
"""


def _config(
    tmp_path: Path,
    database: DatabaseConfig,
    scope: str | None = None,
    index_spec: Path | None = None,
) -> Path:
    if scope is not None:
        (tmp_path / "scope.txt").write_text(scope, encoding="utf-8")
    path = tmp_path / "deployment.toml"
    path.write_text(
        ('scope = "scope.txt"\n' if scope is not None else "")
        + (f'index_specs = ["{index_spec.name}"]\n' if index_spec is not None else "")
        + "[database]\n"
        f'host = "{database.host}"\nport = {database.port}\n'
        f'name = "{database.name}"\nuser = "{database.user}"\n',
        encoding="utf-8",
    )
    return path


def _spec(tmp_path: Path, content: str = _SPEC) -> Path:
    path = tmp_path / "chunks.fake.toml"
    path.write_text(content, encoding="utf-8")
    return path


def _run(monkeypatch: pytest.MonkeyPatch, *args: str) -> object:
    monkeypatch.setenv("EXPLORER_DATABASE_PASSWORD", TEST_PASSWORD.get_secret_value())
    monkeypatch.setattr(sys, "argv", ["explorer-batch", *args])
    with pytest.raises(SystemExit) as caught:
        main()
    return caught.value.code


def test_help_of_embed_export_needs_no_configuration(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(monkeypatch, "embed", "export", "--help") == 0
    assert "--shard-size" in capsys.readouterr().out


@pytest.mark.db
def test_embed_export_writes_the_chunks_in_scope_and_records_its_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: DatabaseConfig
) -> None:
    fill_chunks(database, FakeDspace([corpus_thesis(1), corpus_thesis(2)]), tmp_path / "files")
    config = _config(tmp_path, database, scope="fake-0002\n")
    run_folder = tmp_path / "run"
    arguments = ["embed", "export", str(_spec(tmp_path)), str(run_folder), "--shard-size", "3"]
    assert _run(monkeypatch, "--config", str(config), *arguments) == 0
    manifest = read_export_manifest(run_folder / "in")
    assert manifest.spec.name == "chunks.fake"
    assert (manifest.chunking, manifest.chunks, manifest.theses) == ("corpus", 4, 1)
    assert manifest.encoder == EncoderSpec("embed.fake-hash.v1", {"dimension": 16})
    assert [shard.texts for shard in manifest.shards] == [3 + 7, 1 + 7]
    with connect(database, TEST_PASSWORD) as connection:
        run = connection.execute(
            "SELECT command, outcome FROM catalog.runs ORDER BY id DESC LIMIT 1"
        ).fetchone()
    assert run == ("embed export", "done")


@pytest.mark.db
def test_run_folder_with_an_export_exits_with_78(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    database: DatabaseConfig,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fill_chunks(database, FakeDspace([corpus_thesis(1)]), tmp_path / "files")
    arguments = ["--config", str(_config(tmp_path, database))]
    arguments += ["embed", "export", str(_spec(tmp_path)), str(tmp_path / "run")]
    assert _run(monkeypatch, *arguments) == 0
    assert _run(monkeypatch, *arguments) == EXIT_CONFIGURATION
    assert "exists already" in capsys.readouterr().err


@pytest.mark.db
def test_spec_of_an_unknown_builder_exits_with_78(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    database: DatabaseConfig,
    capsys: pytest.CaptureFixture[str],
) -> None:
    spec = _spec(tmp_path, _SPEC.replace("index.dense.v1", "index.none.v1"))
    arguments = ["embed", "export", str(spec), str(tmp_path / "run")]
    assert (
        _run(monkeypatch, "--config", str(_config(tmp_path, database)), *arguments)
        == EXIT_CONFIGURATION
    )
    assert "unknown index_builder 'index.none.v1'" in capsys.readouterr().err


@pytest.mark.db
@pytest.mark.parametrize(
    ("encoder", "message"),
    [
        ('name = "embed.unknown.v1"', "unknown embedding 'embed.unknown.v1'"),
        ('name = "embed.fake-hash.v1"\ndimenzion = 16', "dimenzion"),
    ],
)
def test_spec_with_an_encoder_the_registry_refuses_exits_with_78_before_the_export(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    database: DatabaseConfig,
    capsys: pytest.CaptureFixture[str],
    encoder: str,
    message: str,
) -> None:
    spec = _spec(tmp_path, _SPEC.split("[encoder]")[0] + f"[encoder]\n{encoder}\n")
    arguments = ["embed", "export", str(spec), str(tmp_path / "run")]
    config = _config(tmp_path, database)
    assert _run(monkeypatch, "--config", str(config), *arguments) == EXIT_CONFIGURATION
    assert message in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


@pytest.mark.db
def test_spec_that_the_deployment_builds_exits_with_78_before_the_export(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    database: DatabaseConfig,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fill_chunks(database, FakeDspace([corpus_thesis(1)]), tmp_path / "files")
    spec = _spec(tmp_path)
    config = _config(tmp_path, database, index_spec=spec)
    arguments = ["embed", "export", str(spec), str(tmp_path / "run")]
    assert _run(monkeypatch, "--config", str(config), *arguments) == EXIT_CONFIGURATION
    assert "the deployment builds index spec chunks.fake" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


class _OtherParams(ConfigModel):
    """Parameters of a builder that is not dense, which only the next test needs."""


@pytest.mark.db
def test_spec_of_a_builder_that_embeds_no_chunks_exits_with_78(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    database: DatabaseConfig,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The registry has only the dense builder, so the command takes another one for dense.
    monkeypatch.setattr(embed, "DenseParams", _OtherParams)
    arguments = ["embed", "export", str(_spec(tmp_path)), str(tmp_path / "run")]
    assert (
        _run(monkeypatch, "--config", str(_config(tmp_path, database)), *arguments)
        == EXIT_CONFIGURATION
    )
    assert "embeds no chunks" in capsys.readouterr().err
