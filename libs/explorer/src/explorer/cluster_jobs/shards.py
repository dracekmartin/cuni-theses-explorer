"""The files of an embedding job on the cluster: shards of texts in, vectors out.

Each run of a job has a folder of its own. An export fills its subfolder `in/` with shards
named `00000.jsonl.gz`, `00001.jsonl.gz` and so on, and with `manifest.json`. A shard is
gzip with one JSON object per line, one for each text to embed. The job writes the vectors
of shard 7 into `out/00007.npy` and describes them in `out/00007.json`. The vector of a
text is found again by the kind and the hash of the text, not by the id of its chunk: an
index builder hands its encoder only the texts, and a reference text belongs to no chunk.
Only this module reads and writes these files.
"""

import gzip
import hashlib
import io
import json
import os
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import cast

import numpy as np
from pydantic import AwareDatetime, Field, ValidationError

from explorer.config import ConfigModel, validate
from explorer.domain import ChunkId, ConfigurationError
from explorer.indexes.specs import IndexSpec
from explorer.models.embedding import EncoderSpec, Vectors
from explorer.models.reference import TextKind

INPUT = "in"
"""The folder of the shards in a run folder."""

OUTPUT = "out"
"""The folder of the vectors in a run folder."""

MANIFEST = "manifest.json"
"""The name of the manifest in the folder of the shards."""

type TextKey = tuple[ChunkId | None, TextKind, str]
"""A text by the id of its chunk, None for a reference text, its kind and its hash."""


class ShardText(ConfigModel):
    """One text that a job embeds, as one line of a shard.

    For example, `{"chunk_id":17,"kind":"chunk","text_hash":"9f2c…","text":"Práce…"}`.
    """

    # None for a reference text of the encoder, which belongs to no chunk.
    chunk_id: ChunkId | None
    kind: TextKind
    text_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    text: str


class ShardFile(ConfigModel):
    """A shard as the manifest of an export lists it."""

    name: str
    # The lines of the shard, its reference texts included.
    texts: int = Field(ge=1)
    # The SHA-256 of the file, so that a job notices a shard damaged on the way.
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ExportManifest(ConfigModel):
    """What one export holds, as `manifest.json` next to its shards."""

    # The index spec whose chunks the export holds. `chunking` and `encoder` are its
    # parameters, so that the job reads them without knowing the builder of the spec.
    spec: IndexSpec
    chunking: str
    # The id of the newest snapshot of the catalog when the export read the chunks.
    snapshot: int
    # The encoder of the index spec, which the job runs on every text.
    encoder: EncoderSpec
    # The numbers of chunks and of theses in all shards, without the reference texts.
    chunks: int
    theses: int
    shards: tuple[ShardFile, ...] = Field(min_length=1)
    exported_at: AwareDatetime


class VectorOrigin(ConfigModel):
    """Where a job embedded a shard: the job, the node, its GPUs and the build of torch."""

    # The id of the SLURM job, `<job>_<task>` in an array of jobs, None outside SLURM.
    job: str | None
    # How often SLURM has returned the job to the queue, 0 on its first start.
    restart: int = Field(ge=0)
    node: str
    # The distinct models of the GPUs on the node, empty without an NVIDIA driver.
    gpus: tuple[str, ...]
    driver: str | None
    # The installed torch, such as `2.14.1+cu126`, whose suffix names its version of CUDA.
    torch: str | None


class ShardVectors(ConfigModel):
    """The description of the vectors of one shard, as `out/<number>.json`."""

    # The input shard, so that an import can tell vectors of another export.
    shard: str
    shard_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    encoder: EncoderSpec
    # One key per row of the vectors, in the order of the lines of the shard.
    keys: tuple[TextKey, ...] = Field(min_length=1)
    # The SHA-256 of `out/<number>.npy`, so that an import notices a file damaged on the way.
    vectors_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    origin: VectorOrigin
    started_at: AwareDatetime
    finished_at: AwareDatetime


def hash_text(text: str) -> str:
    """Return the SHA-256 of `text` in UTF-8 as 64 hexadecimal digits."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def shard_name(number: int) -> str:
    """Return the file name of the shard `number`, such as `00042.jsonl.gz` for 42."""
    return f"{number:05d}.jsonl.gz"


def write_shard(path: Path, texts: Sequence[ShardText]) -> ShardFile:
    """Write `texts` into the shard `path` and return its entry for the manifest.

    With the same zlib, the same texts give the same bytes, because gzip gets no time stamp.
    """
    lines = "".join(text.model_dump_json() + "\n" for text in texts)
    content = gzip.compress(lines.encode("utf-8"), compresslevel=6, mtime=0)
    _write_to_disk(path, content)
    return ShardFile(name=path.name, texts=len(texts), sha256=hashlib.sha256(content).hexdigest())


def read_shard(folder: Path, shard: ShardFile) -> list[ShardText]:
    """Return the texts of a shard in `folder`, in the order of its lines.

    Raises:
        ConfigurationError: The file cannot be read, its SHA-256 differs from `shard`, or
            a line is not a text of a shard.
    """
    path = folder / shard.name
    try:
        content = path.read_bytes()
    except OSError as err:
        raise ConfigurationError(f"{path}: cannot read the shard ({err.strerror})") from err
    if hashlib.sha256(content).hexdigest() != shard.sha256:
        raise ConfigurationError(f"{path}: the SHA-256 differs from the manifest, copy it again")
    texts: list[ShardText] = []
    # Only "\n" ends a line. JSON leaves U+2028 and U+0085 in a text as they are, and
    # splitlines() would cut the text there.
    lines = gzip.decompress(content).decode("utf-8").split("\n")[:-1]
    for number, line in enumerate(lines, 1):
        try:
            texts.append(ShardText.model_validate_json(line))
        except ValidationError:
            # The text of a thesis stays out of the message, which can end up in a log.
            raise ConfigurationError(f"{path}:{number}: not a text of a shard") from None
    return texts


def write_export_manifest(folder: Path, manifest: ExportManifest) -> None:
    """Write `manifest` as `manifest.json` into `folder`."""
    _write_to_disk(folder / MANIFEST, (manifest.model_dump_json(indent=2) + "\n").encode("utf-8"))


def read_export_manifest(folder: Path) -> ExportManifest:
    """Return the manifest of the export in `folder`.

    Raises:
        ConfigurationError: The folder has no manifest, or it does not fit `ExportManifest`.
    """
    path = folder / MANIFEST
    try:
        content: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise ConfigurationError(f"{path}: cannot read the manifest ({err})") from err
    if not isinstance(content, dict):
        raise ConfigurationError(f"{path}: the manifest is not a JSON object")
    # The keys of a JSON object are strings, which isinstance cannot tell pyright.
    return validate(ExportManifest, cast("dict[str, object]", content), str(path))


def find_shard_vectors(folder: Path, number: int) -> ShardVectors | None:
    """Return the description of the vectors of the shard `number` in `folder`, or None.

    The description is written after the vectors, so it exists only next to whole vectors.
    Its `shard_sha256` tells whether they belong to the shard of the export at hand.

    Raises:
        ConfigurationError: The description cannot be read or does not fit `ShardVectors`.
    """
    path = folder / f"{number:05d}.json"
    if not path.is_file():
        return None
    return _read_description(path)


def write_shard_vectors(
    folder: Path,
    number: int,
    vectors: Vectors,
    shard: ShardFile,
    keys: Sequence[TextKey],
    encoder: EncoderSpec,
    origin: VectorOrigin,
    started_at: datetime,
) -> ShardVectors:
    """Write the vectors of the shard `number` and their description into `folder`.

    The vectors go in half precision, as the dense index keeps them, which halves the copy
    back. Each file goes under a temporary name first and is renamed when it is on the
    disk, the description after the vectors, so a job stopped in between leaves no
    description and embeds the shard again.
    """
    if len(vectors) != len(keys):
        raise ValueError(f"{len(vectors)} vectors for {len(keys)} keys")
    buffer = io.BytesIO()
    np.save(buffer, vectors.astype(np.float16), allow_pickle=False)
    content = buffer.getvalue()
    description = ShardVectors(
        shard=shard.name,
        shard_sha256=shard.sha256,
        encoder=encoder,
        keys=tuple(keys),
        vectors_sha256=hashlib.sha256(content).hexdigest(),
        origin=origin,
        started_at=started_at,
        finished_at=datetime.now(started_at.tzinfo),
    )
    _replace(folder / f"{number:05d}.npy", content)
    _replace(folder / f"{number:05d}.json", description.model_dump_json().encode("utf-8"))
    return description


def read_shard_vectors(folder: Path, number: int) -> tuple[ShardVectors, Vectors]:
    """Return the description of the vectors of the shard `number` and the vectors.

    The vectors come back in single precision, one row per key of the description, each
    scaled to norm 1 again, because half precision moves the norm by up to about 1e-4.

    Raises:
        ConfigurationError: A file is missing or invalid, or the SHA-256 or the number of
            rows of the vectors differs from the description.
    """
    path = folder / f"{number:05d}.json"
    description = _read_description(path)
    try:
        content = (folder / f"{number:05d}.npy").read_bytes()
    except OSError as err:
        raise ConfigurationError(f"{path}: cannot read the vectors ({err.strerror})") from err
    if hashlib.sha256(content).hexdigest() != description.vectors_sha256:
        raise ConfigurationError(f"{path}: the SHA-256 of the vectors differs, copy them again")
    vectors: Vectors = np.load(io.BytesIO(content), allow_pickle=False).astype(np.float32)
    if vectors.shape[0] != len(description.keys):
        raise ConfigurationError(
            f"{path}: {vectors.shape[0]} vectors for {len(description.keys)} keys"
        )
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return description, (vectors / norms).astype(np.float32)


def delete_partial_vectors(folder: Path, numbers: range) -> int:
    """Delete the temporary files that killed runs left for the shards `numbers`.

    Only a run that has claimed `numbers` may call it, because another run could be writing
    them. It returns the number of deleted files.
    """
    deleted = 0
    for path in folder.glob("*.part"):
        number = path.name.partition(".")[0]
        if number.isascii() and number.isdigit() and int(number) in numbers:
            path.unlink(missing_ok=True)
            deleted += 1
    return deleted


def _read_description(path: Path) -> ShardVectors:
    try:
        return ShardVectors.model_validate_json(path.read_bytes())
    except OSError as err:
        raise ConfigurationError(f"{path}: cannot read the vectors ({err.strerror})") from err
    except ValidationError as err:
        raise ConfigurationError(
            f"{path}: not a description of vectors ({err.error_count()} problem(s))"
        ) from None


def _replace(path: Path, content: bytes) -> None:
    # A name of its own for each process, so that two runs never write into one file.
    partial = path.with_name(f"{path.name}.{os.getpid()}.part")
    _write_to_disk(partial, content)
    partial.replace(path)


def _write_to_disk(path: Path, content: bytes) -> None:
    # On the disk before a rename gives the file or its folder the final name, so that
    # a power cut cannot leave an empty file under a final name.
    with path.open("wb") as file:
        file.write(content)
        file.flush()
        os.fsync(file.fileno())
