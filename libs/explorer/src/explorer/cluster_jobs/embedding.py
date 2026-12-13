"""`embed_shards` embeds the shards of an export in a job on the cluster.

The job runs without a database. A shard is its unit of work: the vectors of a shard are
written whole, and a shard whose vectors exist is skipped, so a job that stops or returns
to the queue continues with the next shard. A run claims its range of shards with a file
`out/claim-<first>-<last>.json`. It looks for claims of other runs over the same shards
before and after it writes its own, and stops before it embeds anything when it finds one.
Two runs that start at the same moment may thus both stop, but never both embed a shard.
"""

import importlib.metadata
import json
import logging
import os
import re
import socket
from collections import Counter
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import numpy as np

from explorer.cluster_jobs.shards import (
    INPUT,
    OUTPUT,
    ExportManifest,
    ShardText,
    TextKey,
    VectorOrigin,
    delete_partial_vectors,
    find_shard_vectors,
    read_shard,
    write_shard_vectors,
)
from explorer.config import ConfigModel, validate
from explorer.domain import ConfigurationError, Unavailable
from explorer.models.embedding import EmbeddingProvider, Vectors

_logger = logging.getLogger(__name__)
_CLAIM = re.compile(r"claim-(\d{5})-(\d{5})\.json")
# The first line of /proc/driver/nvidia/version, such as "NVRM version: NVIDIA UNIX Open
# Kernel Module for x86_64  615.71.09  Release Build ...".
_DRIVER = re.compile(r"\s(\d+\.\d+(?:\.\d+)?)\s")


class ShardsClaimed(Unavailable):
    """Another run claims some of the shards of the range.

    The message names its job and its node. A claim stays behind when its job was killed,
    and then someone has to delete the file before a run can embed those shards.
    """


class _Claim(ConfigModel):
    job: str | None
    restart: int
    node: str
    pid: int


def find_origin(environment: Mapping[str, str], proc: Path = Path("/proc")) -> VectorOrigin:
    """Return the job, the node, the GPUs and the installed torch of this process, if known.

    The job comes from the variables of SLURM, the GPUs and the driver from the files of the
    NVIDIA driver in `proc`, and torch from its installed metadata, so nothing imports
    torch. On a computer without SLURM, a GPU or torch the matching fields are empty.
    """
    job = environment.get("SLURM_JOB_ID")
    if (array := environment.get("SLURM_ARRAY_JOB_ID")) and (
        task := environment.get("SLURM_ARRAY_TASK_ID")
    ):
        job = f"{array}_{task}"
    try:
        torch = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        torch = None
    return VectorOrigin(
        job=job,
        restart=int(environment.get("SLURM_RESTART_COUNT") or 0),
        node=environment.get("SLURMD_NODENAME") or socket.gethostname(),
        gpus=_read_gpu_models(proc / "driver" / "nvidia" / "gpus"),
        driver=_read_driver(proc / "driver" / "nvidia" / "version"),
        torch=torch,
    )


def embed_shards(
    run_folder: Path,
    manifest: ExportManifest,
    numbers: range,
    encoder: EmbeddingProvider,
    origin: VectorOrigin,
    stopping: Callable[[], bool],
    counts: Counter[str],
) -> bool:
    """Embed the shards `numbers` of the export in `run_folder` and return True.

    `encoder` has to be the encoder of `manifest`. Each text goes through `embed_chunks` or
    `embed_queries` by its kind. The vectors of a shard go to `out/` with `origin`. When
    `stopping` ends the run between two shards, it returns False, and the next run embeds
    the shards that are left.

    Raises:
        ConfigurationError: `numbers` is empty or reaches past the last shard, a shard or
            a claim cannot be read, or `out/` holds vectors of another export or encoder.
        ShardsClaimed: Another run claims a shard of `numbers`.
    """
    if numbers.step != 1:
        raise ValueError(f"shards are embedded one after another, not in steps of {numbers.step}")
    last = len(manifest.shards) - 1
    if not numbers or numbers.start < 0 or numbers.stop - 1 > last:
        raise ConfigurationError(f"shards {_describe(numbers)} outside the shards 0-{last}")
    folder = run_folder / OUTPUT
    folder.mkdir(exist_ok=True)
    with _claim(folder, numbers, origin):
        if deleted := delete_partial_vectors(folder, numbers):
            counts["partial_files_deleted"] += deleted
        for number in numbers:
            shard = manifest.shards[number]
            done = find_shard_vectors(folder, number)
            if done is not None:
                if (done.shard_sha256, done.encoder) != (shard.sha256, manifest.encoder):
                    raise ConfigurationError(
                        f"{folder}: shard {number} has vectors of another export or encoder,"
                        " embed into a new run folder"
                    )
                counts["shards_skipped"] += 1
                continue
            if stopping():
                return False
            started_at = datetime.now(UTC)
            texts = read_shard(run_folder / INPUT, shard)
            keys: list[TextKey] = [(text.chunk_id, text.kind, text.text_hash) for text in texts]
            vectors = _embed(encoder, texts)
            write_shard_vectors(
                folder, number, vectors, shard, keys, manifest.encoder, origin, started_at
            )
            counts["shards"] += 1
            counts["texts"] += len(texts)
            _logger.info("embedded shard %d with %d texts", number, len(texts))
    return True


def split_shards(shards: int, parts: int) -> list[range]:
    """Return `parts` ranges of consecutive shards that hold each of the `shards` shards once.

    Each range goes to one job on its own GPU. The lengths differ by at most one, so the
    jobs end at about the same time. The ranges have no gaps, as `embed_shards` requires,
    and do not overlap, so no job claims a shard of another. For example, 10 shards in
    4 parts give the shards 0-1, 2-4, 5-6 and 7-9.

    Raises:
        ValueError: `parts` is below 1 or above `shards`.
    """
    if not 1 <= parts <= shards:
        raise ValueError(f"{shards} shards cannot be split into {parts} parts")
    return [range(part * shards // parts, (part + 1) * shards // parts) for part in range(parts)]


def _embed(encoder: EmbeddingProvider, texts: Sequence[ShardText]) -> Vectors:
    vectors = np.zeros((len(texts), encoder.dimension), dtype=np.float32)
    for kind, embed in (("chunk", encoder.embed_chunks), ("query", encoder.embed_queries)):
        rows = [row for row, text in enumerate(texts) if text.kind == kind]
        if rows:
            vectors[rows] = embed([texts[row].text for row in rows])
    return vectors


@contextmanager
def _claim(folder: Path, numbers: range, origin: VectorOrigin) -> Generator[None]:
    _check_claims(folder, numbers, origin, None)
    own = folder / f"claim-{numbers.start:05d}-{numbers.stop - 1:05d}.json"
    claim = _Claim(job=origin.job, restart=origin.restart, node=origin.node, pid=os.getpid())
    # Mode x refuses a claim of the same range that another run wrote since the check above.
    try:
        with own.open("x", encoding="utf-8") as file:
            file.write(claim.model_dump_json())
    except FileExistsError:
        raise ShardsClaimed(f"{own}: another run claimed the same shards just now") from None
    try:
        # A run over an overlapping range may have written its claim since the first check.
        _check_claims(folder, numbers, origin, own)
        yield
    finally:
        own.unlink(missing_ok=True)


def _check_claims(folder: Path, numbers: range, origin: VectorOrigin, own: Path | None) -> None:
    for path in folder.glob("claim-*.json"):
        match = _CLAIM.fullmatch(path.name)
        if path == own or match is None:
            continue
        first, last = int(match[1]), int(match[2])
        if last < numbers.start or first > numbers.stop - 1:
            continue
        holder = _read_claim(path)
        if origin.job is not None and holder.job == origin.job and holder.restart < origin.restart:
            # Left by an earlier start of this job, before SLURM returned it to the queue.
            path.unlink(missing_ok=True)
            continue
        raise ShardsClaimed(
            f"{path}: job {holder.job} on {holder.node} claims shards {first}-{last},"
            " delete the file if that job no longer runs"
        )


def _read_claim(path: Path) -> _Claim:
    try:
        content: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise ConfigurationError(f"{path}: cannot read the claim ({err})") from err
    if not isinstance(content, dict):
        raise ConfigurationError(f"{path}: the claim is not a JSON object")
    # The keys of a JSON object are strings, which isinstance cannot tell pyright.
    return validate(_Claim, cast("dict[str, object]", content), str(path))


def _read_gpu_models(folder: Path) -> tuple[str, ...]:
    models: set[str] = set()
    for path in folder.glob("*/information"):
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            name, _, value = line.partition(":")
            if name.strip() == "Model":
                models.add(value.strip())
    return tuple(sorted(models))


def _read_driver(path: Path) -> str | None:
    try:
        first = path.read_text(encoding="utf-8", errors="replace").partition("\n")[0]
    except OSError:
        return None
    match = _DRIVER.search(first)
    return None if match is None else match[1]


def _describe(numbers: range) -> str:
    return f"{numbers.start}-{numbers.stop - 1}"
