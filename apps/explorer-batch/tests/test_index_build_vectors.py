import shutil
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import pytest

from explorer.cluster_jobs.embedding import embed_shards, find_origin
from explorer.cluster_jobs.export import export_chunks
from explorer.cluster_jobs.shards import read_export_manifest
from explorer.cluster_jobs.stored import (
    ChunksOutsideExport,
    count_chunks_outside_export,
    load_stored_vectors,
)
from explorer.db.connection import DatabaseConfig, connect
from explorer.domain import ConfigurationError, ThesisId, Version
from explorer.indexes.builds import find_current_build
from explorer.indexes.specs import IndexSpec
from explorer.models.embedding import EmbeddingProvider, Vectors
from explorer.models.reference import check_reference_outputs
from explorer.stopping import EXIT_LATER
from explorer.testing.corpus import CORPUS_CHUNKING, corpus_thesis, fill_chunks
from explorer.testing.database import TEST_PASSWORD
from explorer.testing.fake_dspace import FakeDspace
from explorer.testing.fake_encoder import FakeEncoder, FakeEncoderParams
from explorer_batch.cli import EXIT_CONFIGURATION, main

pytestmark = [pytest.mark.db, pytest.mark.usefixtures("clean_environment")]

_SPEC = IndexSpec.model_validate(
    {
        "name": "chunks.fake",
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


def _embedded_run(
    database: DatabaseConfig, tmp_path: Path, encoder: EmbeddingProvider | None = None
) -> Path:
    """A run folder with the chunks of the database exported and embedded as on the cluster.

    The job embeds with the turned fake encoder, unless `encoder` is given.
    """
    run_folder = tmp_path / "run-7"
    with connect(database, TEST_PASSWORD) as connection:
        export_chunks(connection, _SPEC, None, run_folder, 3, lambda: False, Counter())
    _embed(run_folder, "7", tmp_path, encoder or _TurnedEncoder())
    return run_folder


def _embed(run_folder: Path, job: str, tmp_path: Path, encoder: EmbeddingProvider) -> None:
    manifest = read_export_manifest(run_folder / "in")
    origin = find_origin({"SLURM_JOB_ID": job, "SLURMD_NODENAME": "uk-g6-05"}, tmp_path)
    numbers = range(len(manifest.shards))
    embed_shards(run_folder, manifest, numbers, encoder, origin, lambda: False, Counter())


def _config(tmp_path: Path, database: DatabaseConfig, dimension: int | None = 16) -> Path:
    """A deployment that names `_SPEC` in index_specs, with `dimension` in its file.

    Without a dimension the deployment names no index spec.
    """
    index_specs = ""
    if dimension is not None:
        spec = tmp_path / f"{_SPEC.name}.toml"
        spec.write_text(
            f'name = "{_SPEC.name}"\nbuilder = "index.dense.v1"\n'
            f'chunking = "{CORPUS_CHUNKING.name}"\n'
            f'[encoder]\nname = "embed.fake-hash.v1"\ndimension = {dimension}\n',
            encoding="utf-8",
        )
        index_specs = f'index_specs = ["{spec.name}"]\n'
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


def test_index_build_from_vectors_fills_the_build_of_the_spec_of_the_deployment(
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
    _embed(second, "8", tmp_path, _TurnedEncoder())
    assert _build(monkeypatch, config, second) == 0
    with connect(database, TEST_PASSWORD) as connection:
        current = find_current_build(connection, _SPEC.name)
    assert current is not None
    assert current.manifest.vectors_from is not None
    assert "job 7 on" in current.manifest.vectors_from


def test_model_of_the_deployment_embeds_the_chunks_that_the_export_does_not_hold(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    database: DatabaseConfig,
    capsys: pytest.CaptureFixture[str],
) -> None:
    files = tmp_path / "files"
    fill_chunks(database, FakeDspace([corpus_thesis(1)]), files)
    # The job embeds like the model of the deployment, which has to pass its reference texts.
    run_folder = _embedded_run(database, tmp_path, _FAKE)
    fill_chunks(database, FakeDspace([corpus_thesis(1), corpus_thesis(2)]), files, full=True)
    assert _build(monkeypatch, _config(tmp_path, database), run_folder) == 0
    out = capsys.readouterr().out
    assert "4 chunks of the versions to add are not in the export (1 of 2 versions)" in out
    assert "texts_embedded_by_the_model 4" in out
    with connect(database, TEST_PASSWORD) as connection:
        current = find_current_build(connection, _SPEC.name)
    assert current is not None
    assert (current.manifest.chunks, current.manifest.theses) == (8, 2)
    assert current.manifest.vectors_from is not None
    assert current.manifest.vectors_from.startswith("embed.fake-hash.v1 in 2 shards of run-7")


def test_count_of_chunks_outside_the_export_ends_when_the_command_stops(
    tmp_path: Path, database: DatabaseConfig
) -> None:
    fill_chunks(database, FakeDspace([corpus_thesis(1)]), tmp_path / "files")
    stored = load_stored_vectors(_embedded_run(database, tmp_path))
    versions = [(ThesisId("fake-0001"), Version(1)), (ThesisId("fake-0002"), Version(1))]
    answers = iter([False, True])
    with connect(database, TEST_PASSWORD) as connection:
        stopped = count_chunks_outside_export(connection, stored, versions, lambda: next(answers))
        counted = count_chunks_outside_export(connection, stored, versions[:1], lambda: False)
    assert stopped is None
    assert counted == ChunksOutsideExport(chunks=0, versions=0, versions_to_add=1)


def test_index_build_stopped_during_the_count_exits_with_75_before_the_build(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: DatabaseConfig
) -> None:
    fill_chunks(database, FakeDspace([corpus_thesis(1)]), tmp_path / "files")
    run_folder = _embedded_run(database, tmp_path)

    def stopped_count(*_: object) -> None:
        return None

    monkeypatch.setattr("explorer_batch.cli.count_chunks_outside_export", stopped_count)
    assert _build(monkeypatch, _config(tmp_path, database), run_folder) == EXIT_LATER
    with connect(database, TEST_PASSWORD) as connection:
        assert find_current_build(connection, _SPEC.name) is None
        tables = connection.execute(
            "SELECT count(*) FROM pg_tables WHERE schemaname LIKE 'index\\_%'"
        ).fetchone()
    assert tables == (0,)


def test_model_that_gives_other_vectors_than_the_job_exits_with_78_before_the_build(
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
    assert "the model of the deployment" in capsys.readouterr().err
    with connect(database, TEST_PASSWORD) as connection:
        assert find_current_build(connection, _SPEC.name) is None
        # The check comes before the builder creates the tables of the build.
        tables = connection.execute(
            "SELECT count(*) FROM pg_tables WHERE schemaname LIKE 'index\\_%'"
        ).fetchone()
    assert tables == (0,)


@pytest.mark.parametrize(
    ("dimension", "message"),
    [
        (None, "the deployment names no index spec chunks.fake in index_specs"),
        (32, "index spec chunks.fake changed since the export"),
    ],
)
def test_index_build_from_vectors_refuses_an_export_of_another_spec_than_the_deployment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    database: DatabaseConfig,
    capsys: pytest.CaptureFixture[str],
    dimension: int | None,
    message: str,
) -> None:
    fill_chunks(database, FakeDspace([corpus_thesis(1)]), tmp_path / "files")
    run_folder = _embedded_run(database, tmp_path)
    config = _config(tmp_path, database, dimension)
    assert _build(monkeypatch, config, run_folder) == EXIT_CONFIGURATION
    assert message in capsys.readouterr().err
