import importlib.metadata
import json
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from explorer.cluster_jobs.embedding import (
    ShardsClaimed,
    embed_shards,
    find_origin,
    split_shards,
)
from explorer.cluster_jobs.shards import (
    ExportManifest,
    ShardText,
    TextKey,
    VectorOrigin,
    hash_text,
    read_shard_vectors,
    shard_name,
    write_export_manifest,
    write_shard,
    write_shard_vectors,
)
from explorer.domain import ChunkId, ConfigurationError
from explorer.indexes.specs import IndexSpec
from explorer.models.embedding import EncoderSpec, Vectors

_ENCODER = EncoderSpec("embed.fake-hash.v1", {"dimension": 4})
_SPEC = IndexSpec.model_validate(
    {
        "name": "chunks.fake",
        "builder": "index.dense.v1",
        "chunking": "test",
        "encoder": {"name": "embed.fake-hash.v1", "dimension": 4},
    }
)
_ORIGIN = VectorOrigin(
    job="7", restart=0, node="fake-node", gpus=("Fake GPU",), driver="1.0", torch=None
)


class _KindEncoder:
    """Gives every chunk the vector (1, 0, 0, 0) and every query (0, 1, 0, 0), and counts texts."""

    def __init__(self) -> None:
        self.embedded = 0

    @property
    def dimension(self) -> int:
        return 4

    def embed_queries(self, texts: Sequence[str]) -> Vectors:
        return self._rows(texts, 1)

    def embed_chunks(self, texts: Sequence[str]) -> Vectors:
        return self._rows(texts, 0)

    def _rows(self, texts: Sequence[str], column: int) -> Vectors:
        self.embedded += len(texts)
        vectors = np.zeros((len(texts), 4), dtype=np.float32)
        vectors[:, column] = 1.0
        return vectors


def _text(chunk_id: int | None, text: str) -> ShardText:
    kind = "chunk" if chunk_id is not None else "query"
    return ShardText(
        chunk_id=None if chunk_id is None else ChunkId(chunk_id),
        kind=kind,
        text_hash=hash_text(text),
        text=text,
    )


def _export(run_folder: Path, shards: int = 3) -> ExportManifest:
    """An export of `shards` shards, each with two chunks and one query."""
    folder = run_folder / "in"
    folder.mkdir(parents=True)
    files = tuple(
        write_shard(
            folder / shard_name(number),
            [
                _text(2 * number + 1, f"Pasáž {2 * number + 1}."),
                _text(2 * number + 2, f"Pasáž {2 * number + 2}."),
                _text(None, f"dotaz {number}"),
            ],
        )
        for number in range(shards)
    )
    manifest = ExportManifest(
        spec=_SPEC,
        chunking="test",
        snapshot=1,
        encoder=_ENCODER,
        chunks=2 * shards,
        theses=1,
        shards=files,
        exported_at=datetime(2026, 12, 1, tzinfo=UTC),
    )
    write_export_manifest(folder, manifest)
    return manifest


def _embed(
    run_folder: Path,
    manifest: ExportManifest,
    numbers: range,
    encoder: _KindEncoder | None = None,
    stopping: Callable[[], bool] = lambda: False,
    origin: VectorOrigin = _ORIGIN,
) -> tuple[bool, Counter[str]]:
    counts: Counter[str] = Counter()
    finished = embed_shards(
        run_folder, manifest, numbers, encoder or _KindEncoder(), origin, stopping, counts
    )
    return finished, counts


def test_each_text_is_embedded_by_its_kind_into_the_vectors_of_its_shard(tmp_path: Path) -> None:
    manifest = _export(tmp_path)
    finished, counts = _embed(tmp_path, manifest, range(3))
    assert finished
    assert counts == Counter(shards=3, texts=9)
    description, vectors = read_shard_vectors(tmp_path / "out", 1)
    assert description.keys == (
        (3, "chunk", hash_text("Pasáž 3.")),
        (4, "chunk", hash_text("Pasáž 4.")),
        (None, "query", hash_text("dotaz 1")),
    )
    assert vectors.tolist() == [[1, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0]]
    assert vectors.dtype == np.float32
    assert (description.shard, description.shard_sha256) == (
        manifest.shards[1].name,
        manifest.shards[1].sha256,
    )
    assert (description.encoder, description.origin) == (_ENCODER, _ORIGIN)


def test_vectors_lie_on_the_disk_in_half_precision(tmp_path: Path) -> None:
    _embed(tmp_path, _export(tmp_path, shards=1), range(1))
    assert np.load(tmp_path / "out" / "00000.npy").dtype == np.float16


def test_shards_with_vectors_are_skipped(tmp_path: Path) -> None:
    manifest = _export(tmp_path)
    _embed(tmp_path, manifest, range(2))
    encoder = _KindEncoder()
    _, counts = _embed(tmp_path, manifest, range(3), encoder)
    assert encoder.embedded == 3
    assert counts == Counter(shards=1, texts=3, shards_skipped=2)


def test_stopped_run_continues_to_the_vectors_of_a_run_that_was_not_stopped(
    tmp_path: Path,
) -> None:
    stopped = tmp_path / "stopped"
    manifest = _export(stopped)
    questions = iter([False, True])
    finished, counts = _embed(stopped, manifest, range(3), stopping=lambda: next(questions))
    assert not finished
    assert counts == Counter(shards=1, texts=3)
    assert sorted(path.name for path in (stopped / "out").iterdir()) == ["00000.json", "00000.npy"]
    _embed(stopped, manifest, range(3))
    whole = tmp_path / "whole"
    _embed(whole, _export(whole), range(3))
    for number in range(3):
        first, first_vectors = read_shard_vectors(stopped / "out", number)
        second, second_vectors = read_shard_vectors(whole / "out", number)
        assert (first.keys, first.vectors_sha256) == (second.keys, second.vectors_sha256)
        assert first_vectors.tolist() == second_vectors.tolist()


@pytest.mark.parametrize("numbers", [range(0), range(2, 4), range(-1, 1)])
def test_range_outside_the_export_is_a_configuration_error(tmp_path: Path, numbers: range) -> None:
    with pytest.raises(ConfigurationError, match="outside the shards 0-2"):
        _embed(tmp_path, _export(tmp_path), numbers)


def test_claim_of_another_job_over_the_range_stops_the_run_before_any_shard(
    tmp_path: Path,
) -> None:
    manifest = _export(tmp_path)
    (tmp_path / "out").mkdir()
    claim = tmp_path / "out" / "claim-00001-00002.json"
    claim.write_text('{"job": "5", "restart": 0, "node": "other", "pid": 1}', encoding="utf-8")
    encoder = _KindEncoder()
    with pytest.raises(ShardsClaimed, match="job 5 on other claims shards 1-2"):
        _embed(tmp_path, manifest, range(2), encoder)
    assert encoder.embedded == 0
    assert claim.exists()
    finished, _ = _embed(tmp_path, manifest, range(1))
    assert finished


def test_claim_of_an_earlier_start_of_the_same_job_is_taken_over(tmp_path: Path) -> None:
    manifest = _export(tmp_path)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "claim-00000-00002.json").write_text(
        '{"job": "7", "restart": 0, "node": "fake-node", "pid": 1}', encoding="utf-8"
    )
    requeued = _ORIGIN.model_copy(update={"restart": 1})
    finished, _ = _embed(tmp_path, manifest, range(3), origin=requeued)
    assert finished


@pytest.mark.parametrize(
    "holder",
    [
        '{"job": "7", "restart": 0, "node": "fake-node", "pid": 1}',
        '{"job": null, "restart": 0, "node": "notebook", "pid": 1}',
    ],
    ids=["same start of the same job", "run outside SLURM"],
)
def test_claim_that_may_belong_to_a_running_process_is_not_taken_over(
    tmp_path: Path, holder: str
) -> None:
    manifest = _export(tmp_path)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "claim-00000-00002.json").write_text(holder, encoding="utf-8")
    with pytest.raises(ShardsClaimed):
        _embed(tmp_path, manifest, range(3))


def test_claim_written_by_another_run_during_the_first_check_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _export(tmp_path)
    (tmp_path / "out").mkdir()
    glob = Path.glob
    checks = 0

    def glob_then_claim(self: Path, pattern: str) -> list[Path]:
        # After the first look of this run, another run claims shards 2-3.
        nonlocal checks
        found = list(glob(self, pattern))
        checks += 1
        if checks == 1:
            claim = '{"job": "5", "restart": 0, "node": "other", "pid": 1}'
            (tmp_path / "out" / "claim-00002-00003.json").write_text(claim, encoding="utf-8")
        return found

    monkeypatch.setattr(Path, "glob", glob_then_claim)
    encoder = _KindEncoder()
    with pytest.raises(ShardsClaimed, match="job 5 on other claims shards 2-3"):
        _embed(tmp_path, manifest, range(3), encoder)
    assert encoder.embedded == 0
    assert [path.name for path in (tmp_path / "out").iterdir()] == ["claim-00002-00003.json"]


def test_vectors_of_another_export_in_the_run_folder_are_refused(tmp_path: Path) -> None:
    _embed(tmp_path, _export(tmp_path), range(3))
    other = tmp_path / "other"
    manifest = _export(other)
    (other / "out").mkdir()
    for path in (tmp_path / "out").iterdir():
        (other / "out" / path.name).write_bytes(path.read_bytes())
    replaced = write_shard(other / "in" / "00000.jsonl.gz", [_text(1, "Jiná pasáž 1.")])
    manifest = manifest.model_copy(update={"shards": (replaced, *manifest.shards[1:])})
    with pytest.raises(ConfigurationError, match="shard 0 has vectors of another export"):
        _embed(other, manifest, range(3))


def test_range_in_steps_is_a_programming_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="steps of 2"):
        _embed(tmp_path, _export(tmp_path), range(0, 3, 2))


def test_run_leaves_no_claim_when_it_ends_or_stops(tmp_path: Path) -> None:
    manifest = _export(tmp_path)
    _embed(tmp_path, manifest, range(1))
    _embed(tmp_path, manifest, range(1, 3), stopping=lambda: True)
    assert list((tmp_path / "out").glob("claim-*")) == []


def test_damaged_shard_is_a_configuration_error_and_leaves_no_claim(tmp_path: Path) -> None:
    manifest = _export(tmp_path)
    path = tmp_path / "in" / manifest.shards[1].name
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ConfigurationError, match="SHA-256 differs"):
        _embed(tmp_path, manifest, range(3))
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == ["00000.json", "00000.npy"]


def test_vectors_damaged_on_the_way_are_refused(tmp_path: Path) -> None:
    _embed(tmp_path, _export(tmp_path, shards=1), range(1))
    path = tmp_path / "out" / "00000.npy"
    path.write_bytes(path.read_bytes()[:-2] + b"\x00\x3c")
    with pytest.raises(ConfigurationError, match="SHA-256 of the vectors differs"):
        read_shard_vectors(tmp_path / "out", 0)


def test_description_with_another_number_of_keys_is_refused(tmp_path: Path) -> None:
    _embed(tmp_path, _export(tmp_path, shards=1), range(1))
    path = tmp_path / "out" / "00000.json"
    content = json.loads(path.read_text(encoding="utf-8"))
    content["keys"] = content["keys"][:2]
    path.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="3 vectors for 2 keys"):
        read_shard_vectors(tmp_path / "out", 0)


def test_vectors_read_back_have_norm_1_again(tmp_path: Path) -> None:
    manifest = _export(tmp_path, shards=1)
    vectors = np.array([[0.1, 0.2, 0.3, 0.4]] * 3, dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    keys: list[TextKey] = [(None, "query", hash_text(str(row))) for row in range(3)]
    started_at = datetime(2026, 12, 1, tzinfo=UTC)
    write_shard_vectors(
        tmp_path, 0, vectors, manifest.shards[0], keys, _ENCODER, _ORIGIN, started_at
    )
    _, read = read_shard_vectors(tmp_path, 0)
    assert np.allclose(np.linalg.norm(read, axis=1), 1.0, atol=1e-6)
    assert np.allclose(read, vectors, atol=1e-3)


def test_vectors_and_keys_have_to_match_in_number(tmp_path: Path) -> None:
    manifest = _export(tmp_path, shards=1)
    with pytest.raises(ValueError, match="2 vectors for 1 keys"):
        write_shard_vectors(
            tmp_path,
            0,
            np.zeros((2, 4), dtype=np.float32),
            manifest.shards[0],
            [(None, "query", hash_text("x"))],
            _ENCODER,
            _ORIGIN,
            datetime(2026, 12, 1, tzinfo=UTC),
        )


def test_origin_names_the_job_the_node_the_gpus_and_the_driver(tmp_path: Path) -> None:
    proc = tmp_path / "proc"
    # Linux names the folders by the bus, such as 0000:01:00.0, which Windows refuses.
    for bus, model in (("gpu-1", "NVIDIA L40S"), ("gpu-2", "NVIDIA L40S")):
        gpu = proc / "driver" / "nvidia" / "gpus" / bus
        gpu.mkdir(parents=True)
        (gpu / "information").write_text(f"Model: \t\t {model}\nIRQ: \t 585\n", encoding="utf-8")
    (proc / "driver" / "nvidia" / "version").write_text(
        "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  615.71.09  Release Build\n",
        encoding="utf-8",
    )
    environment = {
        "SLURM_JOB_ID": "39623291",
        "SLURM_RESTART_COUNT": "2",
        "SLURMD_NODENAME": "uk-g6-05",
    }
    origin = find_origin(environment, proc)
    assert (origin.job, origin.restart, origin.node, origin.gpus, origin.driver) == (
        "39623291",
        2,
        "uk-g6-05",
        ("NVIDIA L40S",),
        "615.71.09",
    )


def test_origin_of_a_task_of_an_array_names_the_array_and_the_task(tmp_path: Path) -> None:
    environment = {
        "SLURM_JOB_ID": "100",
        "SLURM_ARRAY_JOB_ID": "99",
        "SLURM_ARRAY_TASK_ID": "3",
        "SLURMD_NODENAME": "uk-g6-06",
    }
    assert find_origin(environment, tmp_path).job == "99_3"


def test_origin_without_slurm_and_a_driver_has_empty_fields(tmp_path: Path) -> None:
    origin = find_origin({}, tmp_path)
    assert (origin.job, origin.gpus, origin.driver) == (None, (), None)
    assert origin.node
    try:
        installed: str | None = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        installed = None
    assert origin.torch == installed


def test_file_that_only_looks_like_a_claim_is_ignored(tmp_path: Path) -> None:
    manifest = _export(tmp_path)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "claim-notes.json").write_text("{}", encoding="utf-8")
    finished, _ = _embed(tmp_path, manifest, range(3))
    assert finished


@pytest.mark.parametrize(
    ("content", "message"), [("not json", "cannot read"), ("[]", "not a JSON")]
)
def test_claim_that_cannot_be_read_is_a_configuration_error(
    tmp_path: Path, content: str, message: str
) -> None:
    manifest = _export(tmp_path)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "claim-00000-00000.json").write_text(content, encoding="utf-8")
    with pytest.raises(ConfigurationError, match=message):
        _embed(tmp_path, manifest, range(3))


def test_missing_vectors_are_a_configuration_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="cannot read the vectors"):
        read_shard_vectors(tmp_path, 0)


def test_description_that_does_not_fit_is_a_configuration_error(tmp_path: Path) -> None:
    _embed(tmp_path, _export(tmp_path, shards=1), range(1))
    (tmp_path / "out" / "00000.json").write_text('{"shard": "x"}', encoding="utf-8")
    with pytest.raises(ConfigurationError, match="not a description of vectors"):
        read_shard_vectors(tmp_path / "out", 0)


def test_origin_without_torch_names_no_torch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    assert find_origin({}, tmp_path).torch is None


def test_temporary_files_of_killed_runs_are_deleted_only_in_the_claimed_range(
    tmp_path: Path,
) -> None:
    manifest = _export(tmp_path)
    (tmp_path / "out").mkdir()
    inside = tmp_path / "out" / "00001.npy.123.part"
    outside = tmp_path / "out" / "00005.json.9.part"
    inside.write_bytes(b"half")
    outside.write_bytes(b"half")
    _, counts = _embed(tmp_path, manifest, range(3))
    assert counts["partial_files_deleted"] == 1
    assert not inside.exists()
    assert outside.exists()


@given(st.data())
def test_parts_hold_each_shard_once_in_ranges_that_differ_by_at_most_one(
    data: st.DataObject,
) -> None:
    shards = data.draw(st.integers(min_value=1, max_value=10_000))
    parts = data.draw(st.integers(min_value=1, max_value=shards))
    ranges = split_shards(shards, parts)
    assert len(ranges) == parts
    assert [number for part in ranges for number in part] == list(range(shards))
    assert all(part.step == 1 and len(part) > 0 for part in ranges)
    assert max(map(len, ranges)) - min(map(len, ranges)) <= 1


def test_ten_shards_in_four_parts() -> None:
    assert split_shards(10, 4) == [range(2), range(2, 5), range(5, 7), range(7, 10)]


@pytest.mark.parametrize(("shards", "parts"), [(3, 4), (3, 0)])
def test_shards_cannot_be_split_into_more_parts_than_shards_or_none(
    shards: int, parts: int
) -> None:
    with pytest.raises(ValueError, match="cannot be split"):
        split_shards(shards, parts)
