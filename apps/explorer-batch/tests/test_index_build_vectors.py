import shutil
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import pytest

from explorer.cluster_jobs.embedding import embed_shards, find_origin
from explorer.cluster_jobs.export import export_chunks
from explorer.cluster_jobs.shards import read_export_manifest
from explorer.db.connection import DatabaseConfig, connect
from explorer.domain import ConfigurationError
from explorer.indexes.builds import find_current_build
from explorer.indexes.specs import IndexSpec
from explorer.models.embedding import Vectors
from explorer.models.reference import check_reference_outputs
from explorer.testing.corpus import CORPUS_CHUNKING, corpus_thesis, fill_chunks
from explorer.testing.database import TEST_PASSWORD
from explorer.testing.fake_dspace import FakeDspace
from explorer.testing.fake_encoder import FakeEncoder, FakeEncoderParams
from explorer_batch.cli import EXIT_CONFIGURATION, main

pytestmark = [pytest.mark.db, pytest.mark.usefixtures("clean_environment")]

_SPEC = IndexSpec.model_validate(
    {
        "name": "chunks.fake-cluster",
        "builder": "index.dense.v1",
        "chunking": CORPUS_CHUNKING.name,
        "encoder": {"name": "embed.fake-hash.v1", "dimension": 16},
    }
)
_FAKE = FakeEncoder(FakeEncoderParams(dimension=16))


class _TurnedEncoder:
    """The fake encoder with every vector turned around, so a build tells its vectors apart."""

    @property
    def dimension(self) -> int:
        return 16

    def embed_queries(self, texts: Sequence[str]) -> Vectors:
        return -_FAKE.embed_queries(texts)

    def embed_chunks(self, texts: Sequence[str]) -> Vectors:
        return -_FAKE.embed_chunks(texts)


def _embedded_run(database: DatabaseConfig, tmp_path: Path) -> Path:
    """A run folder with the chunks of the database exported and embedded as on the cluster."""
    run_folder = tmp_path / "run-7"
    with connect(database, TEST_PASSWORD) as connection:
        export_chunks(connection, _SPEC, None, run_folder, 3, lambda: False, Counter())
    _embed(run_folder, "7", tmp_path)
    return run_folder


def _embed(run_folder: Path, job: str, tmp_path: Path) -> None:
    manifest = read_export_manifest(run_folder / "in")
    origin = find_origin({"SLURM_JOB_ID": job, "SLURMD_NODENAME": "uk-g6-05"}, tmp_path)
    numbers = range(len(manifest.shards))
    embed_shards(run_folder, manifest, numbers, _TurnedEncoder(), origin, lambda: False, Counter())


def _config(tmp_path: Path, database: DatabaseConfig, index_specs: str = "") -> Path:
    path = tmp_path / "deployment.toml"
    path.write_text(
        index_specs + "[database]\n"
        f'host = "{database.host}"\nport = {database.port}\n'
        f'name = "{database.name}"\nuser = "{database.user}"\n',
        encoding="utf-8",
    )
    return path


def _build(monkeypatch: pytest.MonkeyPatch, config: Path, run_folder: Path) -> object:
    monkeypatch.setenv("EXPLORER_DATABASE_PASSWORD", TEST_PASSWORD.get_secret_value())
    arguments = ["--config", str(config), "index", "build", "--vectors", str(run_folder)]
    monkeypatch.setattr(sys, "argv", ["explorer-batch", *arguments])
    with pytest.raises(SystemExit) as caught:
        main()
    return caught.value.code


def test_index_build_from_vectors_builds_the_spec_of_the_export_from_its_vectors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: DatabaseConfig
) -> None:
    fill_chunks(database, FakeDspace([corpus_thesis(1), corpus_thesis(2)]), tmp_path / "files")
    run_folder = _embedded_run(database, tmp_path)
    assert _build(monkeypatch, _config(tmp_path, database), run_folder) == 0
    with connect(database, TEST_PASSWORD) as connection:
        current = find_current_build(connection, _SPEC.name)
    assert current is not None
    manifest = current.manifest
    assert (manifest.chunks, manifest.theses) == (8, 2)
    assert manifest.vectors_from is not None
    assert manifest.vectors_from.startswith(
        "embed.fake-hash.v1 in 3 shards of run-7, job 7 on uk-g6-05"
    )
    # The reference outputs come from the stored vectors, not from the model of the spec.
    assert manifest.reference_outputs is not None
    check_reference_outputs(_TurnedEncoder(), manifest.reference_outputs, "stored vectors")
    with pytest.raises(ConfigurationError):
        check_reference_outputs(_FAKE, manifest.reference_outputs, "the model")


def test_run_that_adds_no_vectors_keeps_their_origin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: DatabaseConfig
) -> None:
    fill_chunks(database, FakeDspace([corpus_thesis(1)]), tmp_path / "files")
    config = _config(tmp_path, database)
    first = _embedded_run(database, tmp_path)
    assert _build(monkeypatch, config, first) == 0
    # A copy of the export, because a second export would rename a second folder of new
    # files. On Windows the rename waits while another process, such as the virus scanner,
    # still reads them.
    second = tmp_path / "run-8"
    shutil.copytree(first / "in", second / "in")
    _embed(second, "8", tmp_path)
    assert _build(monkeypatch, config, second) == 0
    with connect(database, TEST_PASSWORD) as connection:
        current = find_current_build(connection, _SPEC.name)
    assert current is not None
    assert current.manifest.vectors_from is not None
    assert "job 7 on" in current.manifest.vectors_from


def test_index_build_from_vectors_refuses_chunks_that_the_export_does_not_hold(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    database: DatabaseConfig,
    capsys: pytest.CaptureFixture[str],
) -> None:
    files = tmp_path / "files"
    fill_chunks(database, FakeDspace([corpus_thesis(1)]), files)
    run_folder = _embedded_run(database, tmp_path)
    fill_chunks(database, FakeDspace([corpus_thesis(1), corpus_thesis(2)]), files, full=True)
    assert _build(monkeypatch, _config(tmp_path, database), run_folder) == EXIT_CONFIGURATION
    assert "1 of 2 versions to build have chunks that the export" in capsys.readouterr().err
    with connect(database, TEST_PASSWORD) as connection:
        assert find_current_build(connection, _SPEC.name) is None
        # The check comes before the builder creates the tables of the build.
        tables = connection.execute(
            "SELECT count(*) FROM pg_tables WHERE schemaname LIKE 'index\\_%'"
        ).fetchone()
    assert tables == (0,)


def test_index_build_from_vectors_refuses_a_spec_that_the_deployment_builds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    database: DatabaseConfig,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fill_chunks(database, FakeDspace([corpus_thesis(1)]), tmp_path / "files")
    run_folder = _embedded_run(database, tmp_path)
    spec = tmp_path / f"{_SPEC.name}.toml"
    spec.write_text(
        f'name = "{_SPEC.name}"\nbuilder = "index.dense.v1"\n'
        f'chunking = "{CORPUS_CHUNKING.name}"\n'
        '[encoder]\nname = "embed.fake-hash.v1"\ndimension = 16\n',
        encoding="utf-8",
    )
    config = _config(tmp_path, database, f'index_specs = ["{spec.name}"]\n')
    assert _build(monkeypatch, config, run_folder) == EXIT_CONFIGURATION
    assert "the deployment builds index spec chunks.fake-cluster" in capsys.readouterr().err
