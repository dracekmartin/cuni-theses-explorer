import os
import signal
import subprocess
import sys
import sysconfig
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest
import typer

from explorer.cluster_jobs.shards import (
    ExportManifest,
    ShardFile,
    ShardText,
    hash_text,
    read_shard_vectors,
    shard_name,
    write_export_manifest,
    write_shard,
)
from explorer.domain import ChunkId
from explorer.indexes.specs import IndexSpec
from explorer.models.embedding import EncoderSpec
from explorer_batch.cli import EXIT_CONFIGURATION, EXIT_LATER, main
from explorer_batch.embed import parse_part, parse_shard_range, pick_part

pytestmark = pytest.mark.usefixtures("clean_environment")


def _export(run_folder: Path, shards: int = 3, words: int = 4) -> None:
    """An export of the fake encoder, each shard with a chunk of `words` words and a query."""
    folder = run_folder / "in"
    folder.mkdir(parents=True)
    files: list[ShardFile] = []
    for number in range(shards):
        texts = [
            f"Pasáž {number} " + " ".join(f"slovo{index}" for index in range(words)),
            f"dotaz {number}",
        ]
        files.append(
            write_shard(
                folder / shard_name(number),
                [
                    ShardText(
                        chunk_id=ChunkId(number + 1),
                        kind="chunk",
                        text_hash=hash_text(texts[0]),
                        text=texts[0],
                    ),
                    ShardText(
                        chunk_id=None, kind="query", text_hash=hash_text(texts[1]), text=texts[1]
                    ),
                ],
            )
        )
    spec = IndexSpec.model_validate(
        {
            "name": "chunks.fake",
            "builder": "index.dense.v1",
            "chunking": "test",
            "encoder": {"name": "embed.fake-hash.v1", "dimension": 16},
        }
    )
    manifest = ExportManifest(
        spec=spec,
        chunking="test",
        snapshot=1,
        encoder=EncoderSpec("embed.fake-hash.v1", {"dimension": 16}),
        chunks=shards,
        theses=1,
        shards=tuple(files),
        exported_at=datetime(2026, 12, 1, tzinfo=UTC),
    )
    write_export_manifest(folder, manifest)


def _run(monkeypatch: pytest.MonkeyPatch, *args: str) -> object:
    monkeypatch.setattr(sys, "argv", ["explorer-batch", *args])
    with pytest.raises(SystemExit) as caught:
        main()
    return caught.value.code


def _done(run_folder: Path) -> list[str]:
    # The descriptions of finished shards, not the claim of the run.
    return sorted(path.name for path in (run_folder / "out").glob("[0-9]*.json"))


def test_embed_run_embeds_every_shard_without_a_deployment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _export(tmp_path)
    monkeypatch.setenv("SLURM_JOB_ID", "42")
    for name in ("SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_RESTART_COUNT"):
        monkeypatch.delenv(name, raising=False)
    assert _run(monkeypatch, "embed", "run", str(tmp_path), "--device", "cpu") == 0
    assert _done(tmp_path) == ["00000.json", "00001.json", "00002.json"]
    description, vectors = read_shard_vectors(tmp_path / "out", 2)
    assert vectors.shape == (2, 16)
    assert (description.origin.job, description.origin.restart) == ("42", 0)
    assert "embed run: done" in capsys.readouterr().out


def test_embed_run_embeds_only_the_shards_it_names(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _export(tmp_path)
    arguments = ["embed", "run", str(tmp_path), "--device", "cpu", "--shards", "1-2"]
    assert _run(monkeypatch, *arguments) == 0
    assert _done(tmp_path) == ["00001.json", "00002.json"]


def test_embed_run_without_an_export_exits_with_78(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(monkeypatch, "embed", "run", str(tmp_path), "--device", "cpu") == EXIT_CONFIGURATION
    assert "cannot read the manifest" in capsys.readouterr().err


def test_embed_run_past_the_last_shard_exits_with_78(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _export(tmp_path)
    arguments = ["embed", "run", str(tmp_path), "--device", "cpu", "--shards", "2-3"]
    assert _run(monkeypatch, *arguments) == EXIT_CONFIGURATION


def test_embed_run_over_shards_another_job_claims_exits_with_75(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _export(tmp_path)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "claim-00000-00000.json").write_text(
        '{"job": "5", "restart": 0, "node": "other", "pid": 1}', encoding="utf-8"
    )
    assert _run(monkeypatch, "embed", "run", str(tmp_path), "--device", "cpu") == EXIT_LATER
    assert "job 5 on other" in capsys.readouterr().err


@pytest.mark.parametrize("shards", ["x", "3-", "5-3", "-1"])
@pytest.mark.parametrize("exported", [3, 0], ids=["with an export", "without one"])
def test_embed_run_with_a_wrong_range_exits_with_2(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, shards: str, exported: int
) -> None:
    if exported:
        _export(tmp_path, shards=exported)
    arguments = ["embed", "run", str(tmp_path), "--device", "cpu", "--shards", shards]
    assert _run(monkeypatch, *arguments) == 2


@pytest.mark.parametrize(
    ("text", "expected"),
    [(None, None), ("3-4", range(3, 5)), ("7", range(7, 8)), (" 0-0 ", range(1))],
)
def test_shard_range_names_its_first_and_last_shard(
    text: str | None, expected: range | None
) -> None:
    assert parse_shard_range(text) == expected


def test_wrong_shard_range_is_a_bad_parameter() -> None:
    with pytest.raises(typer.BadParameter, match="ends before it starts"):
        parse_shard_range("4-3")


def test_embed_run_embeds_only_its_part_of_the_shards(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _export(tmp_path)
    arguments = ["embed", "run", str(tmp_path), "--device", "cpu", "--part", "2/2"]
    assert _run(monkeypatch, *arguments) == 0
    assert _done(tmp_path) == ["00001.json", "00002.json"]


def test_embed_run_with_more_parts_than_shards_exits_with_78(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _export(tmp_path)
    arguments = ["embed", "run", str(tmp_path), "--device", "cpu", "--part", "1/4"]
    assert _run(monkeypatch, *arguments) == EXIT_CONFIGURATION
    assert "the export has 3 shards, fewer than 4 parts" in capsys.readouterr().err


@pytest.mark.parametrize(
    "selection",
    [["--part", "0/2"], ["--part", "3/2"], ["--part", "x"], ["--part", "1/2", "--shards", "0"]],
)
def test_embed_run_with_a_wrong_part_exits_with_2(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, selection: list[str]
) -> None:
    _export(tmp_path)
    arguments = ["embed", "run", str(tmp_path), "--device", "cpu", *selection]
    assert _run(monkeypatch, *arguments) == 2
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(("text", "expected"), [(None, None), ("2/4", (2, 4)), (" 1/1 ", (1, 1))])
def test_part_names_its_number_and_the_number_of_parts(
    text: str | None, expected: tuple[int, int] | None
) -> None:
    assert parse_part(text) == expected


def test_part_of_an_export_is_its_range_of_shards() -> None:
    assert pick_part(10, 2, 4) == range(2, 5)


@pytest.mark.linux
def test_sigterm_stops_embed_run_after_the_shard_in_progress_with_75(tmp_path: Path) -> None:
    # Long texts, so that the signal finds a shard in progress and the run cannot finish all
    # shards before it comes.
    shards = 30
    _export(tmp_path, shards=shards, words=100_000)
    environment = {
        name: value for name, value in os.environ.items() if not name.startswith("EXPLORER_")
    }
    program = Path(sysconfig.get_path("scripts")) / "explorer-batch"
    command = [str(program), "embed", "run", str(tmp_path), "--device", "cpu"]
    # The program of this workspace with a path from the tests, no input of a user.
    process = subprocess.Popen(  # noqa: S603
        command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    deadline = time.monotonic() + 60
    while not _done(tmp_path) and time.monotonic() < deadline and process.poll() is None:
        time.sleep(0.05)
    process.send_signal(signal.SIGTERM)
    _, errors = process.communicate(timeout=60)
    assert process.returncode == EXIT_LATER, errors.decode("utf-8", "replace")
    done = _done(tmp_path)
    assert 0 < len(done) < shards
    for name in done:
        read_shard_vectors(tmp_path / "out", int(name.partition(".")[0]))
    assert list((tmp_path / "out").glob("claim-*")) == []
    assert list((tmp_path / "out").glob("*.part")) == []
