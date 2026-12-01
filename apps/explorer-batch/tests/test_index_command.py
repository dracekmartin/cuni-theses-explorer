import sys
from collections.abc import Sequence
from pathlib import Path

import pytest
from psycopg import sql

from explorer.db.connection import DatabaseConfig, connect
from explorer.indexes.builds import CurrentBuild, find_current_build, schema_of_build
from explorer.testing.corpus import corpus_thesis, fill_chunks
from explorer.testing.database import TEST_PASSWORD
from explorer.testing.fake_dspace import FakeDspace
from explorer_batch.batch import StopFlag
from explorer_batch.cli import EXIT_CONFIGURATION, EXIT_LATER, main

pytestmark = [pytest.mark.db, pytest.mark.usefixtures("clean_environment")]


def _config(
    tmp_path: Path,
    database: DatabaseConfig,
    specs: Sequence[str] = ("chunks.fake",),
    encoder: str = "embed.fake-hash.v1",
) -> Path:
    for name in specs:
        (tmp_path / f"{name}.toml").write_text(
            f'name = "{name}"\nbuilder = "index.dense.v1"\nchunking = "corpus"\n'
            f'[encoder]\nname = "{encoder}"\ndimension = 16\n',
            encoding="utf-8",
        )
    listed = ", ".join(f'"{name}.toml"' for name in specs)
    path = tmp_path / f"deployment-{len(specs)}-{specs[0] if specs else 'none'}.toml"
    path.write_text(
        (f"index_specs = [{listed}]\n" if specs else "") + "[database]\n"
        f'host = "{database.host}"\nport = {database.port}\n'
        f'name = "{database.name}"\nuser = "{database.user}"\n',
        encoding="utf-8",
    )
    return path


def _run(monkeypatch: pytest.MonkeyPatch, config: Path) -> object:
    monkeypatch.setenv("EXPLORER_DATABASE_PASSWORD", TEST_PASSWORD.get_secret_value())
    monkeypatch.setattr(sys, "argv", ["explorer-batch", "--config", str(config), "index", "build"])
    with pytest.raises(SystemExit) as caught:
        main()
    return caught.value.code


def _stop_from(question: int) -> object:
    asked = 0

    def is_set(_: StopFlag) -> bool:
        nonlocal asked
        asked += 1
        return asked >= question

    return is_set


def _runs(database: DatabaseConfig) -> list[tuple[str, str]]:
    with connect(database, TEST_PASSWORD) as connection:
        return connection.execute(
            "SELECT command, outcome FROM catalog.runs WHERE command = 'index build' ORDER BY id"
        ).fetchall()


def _current(database: DatabaseConfig, name: str) -> CurrentBuild | None:
    with connect(database, TEST_PASSWORD) as connection:
        return find_current_build(connection, name)


def _entries(database: DatabaseConfig, build_id: int) -> list[tuple[object, ...]]:
    with connect(database, TEST_PASSWORD) as connection:
        return connection.execute(
            sql.SQL(
                "SELECT chunk_id, thesis_id, version, source, vector::text FROM {}.entries"
                " ORDER BY chunk_id"
            ).format(sql.Identifier(schema_of_build(build_id)))
        ).fetchall()


def test_index_build_fills_the_build_of_each_spec(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: DatabaseConfig
) -> None:
    fill_chunks(database, FakeDspace([corpus_thesis(1), corpus_thesis(2)]), tmp_path / "files")
    config = _config(tmp_path, database, ("chunks.fake", "chunks.other"))
    assert _run(monkeypatch, config) == 0
    assert _runs(database) == [("index build", "done")]
    for name in ("chunks.fake", "chunks.other"):
        current = _current(database, name)
        assert current is not None
        assert current.manifest.chunks == 8


def test_stopped_index_build_continues_to_what_a_whole_run_builds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: DatabaseConfig
) -> None:
    theses = [corpus_thesis(number, sentences=9) for number in range(1, 4)]
    fill_chunks(database, FakeDspace(theses), tmp_path / "files")
    stopped = _config(tmp_path, database, ("chunks.fake",))
    # The run asks before the spec and before each batch, so it stops after its first batch.
    with monkeypatch.context() as patch:
        patch.setattr(StopFlag, "is_set", _stop_from(3))
        assert _run(monkeypatch, stopped) == EXIT_LATER
    assert _current(database, "chunks.fake") is None
    assert _run(monkeypatch, stopped) == 0
    assert _run(monkeypatch, _config(tmp_path, database, ("chunks.whole",))) == 0
    assert _runs(database) == [("index build", outcome) for outcome in ("stopped", "done", "done")]
    found, expected = _current(database, "chunks.fake"), _current(database, "chunks.whole")
    assert found is not None
    assert expected is not None
    assert _entries(database, found.build_id) == _entries(database, expected.build_id)
    assert (found.manifest.chunks, found.manifest.theses, found.manifest.revision) == (
        expected.manifest.chunks,
        expected.manifest.theses,
        expected.manifest.revision,
    )


def test_stop_between_two_specs_leaves_the_second_one_to_the_next_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, database: DatabaseConfig
) -> None:
    fill_chunks(database, FakeDspace([corpus_thesis(1), corpus_thesis(2)]), tmp_path / "files")
    config = _config(tmp_path, database, ("chunks.fake", "chunks.other"))
    # The run asks before the first spec, before its one batch, before its vector index and
    # before the second spec.
    with monkeypatch.context() as patch:
        patch.setattr(StopFlag, "is_set", _stop_from(4))
        assert _run(monkeypatch, config) == EXIT_LATER
    assert _current(database, "chunks.fake") is not None
    assert _current(database, "chunks.other") is None
    assert _run(monkeypatch, config) == 0
    assert _current(database, "chunks.other") is not None


def test_unknown_encoder_exits_with_78_before_the_run_starts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    database: DatabaseConfig,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = _config(tmp_path, database, encoder="embed.no-such-model.v1")
    assert _run(monkeypatch, config) == EXIT_CONFIGURATION
    assert "embed.no-such-model.v1" in capsys.readouterr().err
    assert _runs(database) == []


def test_deployment_without_index_specs_exits_with_78(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    database: DatabaseConfig,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _run(monkeypatch, _config(tmp_path, database, ())) == EXIT_CONFIGURATION
    assert "names no index spec" in capsys.readouterr().err
