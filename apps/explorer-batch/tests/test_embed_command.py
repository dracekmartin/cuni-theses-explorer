import sys
from collections.abc import Sequence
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
    index_specs: Sequence[Path] = (),
    scope: str | None = None,
) -> Path:
    if scope is not None:
        (tmp_path / "scope.txt").write_text(scope, encoding="utf-8")
    listed = ", ".join(f'"{spec.name}"' for spec in index_specs)
    path = tmp_path / "deployment.toml"
    path.write_text(
        ('scope = "scope.txt"\n' if scope is not None else "")
        + f"index_specs = [{listed}]\n"
        + "[database]\n"
        f'host = "{database.host}"\nport = {database.port}\n'
        f'name = "{database.name}"\nuser = "{database.user}"\n',
        encoding="utf-8",
    )
    return path


def _spec(tmp_path: Path, content: str = _SPEC, name: str = "chunks.fake") -> Path:
    path = tmp_path / f"{name}.toml"
    path.write_text(content.replace('"chunks.fake"', f'"{name}"', 1), encoding="utf-8")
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
def test_embed_export_writes_the_chunks_in_scope_of_the_spec_of_the_deployment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: DatabaseConfig
) -> None:
    fill_chunks(database, FakeDspace([corpus_thesis(1), corpus_thesis(2)]), tmp_path / "files")
    config = _config(tmp_path, database, [_spec(tmp_path)], scope="fake-0002\n")
    run_folder = tmp_path / "run"
    arguments = ["embed", "export", str(run_folder), "--shard-size", "3"]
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
    arguments = ["--config", str(_config(tmp_path, database, [_spec(tmp_path)]))]
    arguments += ["embed", "export", str(tmp_path / "run")]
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
    arguments = ["embed", "export", str(tmp_path / "run")]
    config = _config(tmp_path, database, [spec])
    assert _run(monkeypatch, "--config", str(config), *arguments) == EXIT_CONFIGURATION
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
    arguments = ["embed", "export", str(tmp_path / "run")]
    config = _config(tmp_path, database, [spec])
    assert _run(monkeypatch, "--config", str(config), *arguments) == EXIT_CONFIGURATION
    assert message in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


@pytest.mark.db
@pytest.mark.parametrize(
    ("listed", "named", "message"),
    [
        (["chunks.fake"], ["--spec", "chunks.other"], "names no index spec chunks.other in"),
        ([], [], "names no dense index spec in index_specs"),
    ],
)
def test_spec_that_the_deployment_does_not_name_exits_with_78_before_the_export(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    database: DatabaseConfig,
    capsys: pytest.CaptureFixture[str],
    listed: list[str],
    named: list[str],
    message: str,
) -> None:
    fill_chunks(database, FakeDspace([corpus_thesis(1)]), tmp_path / "files")
    config = _config(tmp_path, database, [_spec(tmp_path, name=name) for name in listed])
    arguments = ["embed", "export", str(tmp_path / "run"), *named]
    assert _run(monkeypatch, "--config", str(config), *arguments) == EXIT_CONFIGURATION
    assert message in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


@pytest.mark.db
def test_deployment_with_two_dense_specs_exports_the_one_that_spec_names(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    database: DatabaseConfig,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fill_chunks(database, FakeDspace([corpus_thesis(1)]), tmp_path / "files")
    specs = [_spec(tmp_path), _spec(tmp_path, name="chunks.fake-2")]
    config = _config(tmp_path, database, specs)
    run_folder = tmp_path / "run"
    arguments = ["--config", str(config), "embed", "export", str(run_folder)]
    assert _run(monkeypatch, *arguments) == EXIT_CONFIGURATION
    assert "pick one of the dense index specs chunks.fake, chunks.fake-2 with --spec" in (
        capsys.readouterr().err
    )
    assert _run(monkeypatch, *arguments, "--spec", "chunks.fake-2") == 0
    assert read_export_manifest(run_folder / "in").spec.name == "chunks.fake-2"


class _OtherParams(ConfigModel):
    """Parameters of a builder that is not dense, which only the next test needs."""


@pytest.mark.db
@pytest.mark.parametrize(
    ("named", "message"),
    [
        (["--spec", "chunks.fake"], "index.dense.v1 embeds no chunks"),
        ([], "names no dense index spec in index_specs"),
    ],
)
def test_spec_of_a_builder_that_embeds_no_chunks_exits_with_78(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    database: DatabaseConfig,
    capsys: pytest.CaptureFixture[str],
    named: list[str],
    message: str,
) -> None:
    # The registry has only the dense builder, so the command takes another one for dense.
    monkeypatch.setattr(embed, "DenseParams", _OtherParams)
    config = _config(tmp_path, database, [_spec(tmp_path)])
    arguments = ["embed", "export", str(tmp_path / "run"), *named]
    assert _run(monkeypatch, "--config", str(config), *arguments) == EXIT_CONFIGURATION
    assert message in capsys.readouterr().err
