"""Shards of texts for an embedding job on the cluster, and the manifest of their export.

Each run of a job has a folder of its own. An export fills its subfolder `in/` with shards
named `00000.jsonl.gz`, `00001.jsonl.gz` and so on, and with `manifest.json`. A shard is
gzip with one JSON object per line, one for each text to embed. The vector of a text is
found again by the kind and the hash of the text, not by the id of its chunk: an index
builder hands its encoder only the texts, and a reference text belongs to no chunk. Only
this module reads and writes these files.
"""

import gzip
import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from pydantic import AwareDatetime, Field, ValidationError

from explorer.config import ConfigModel, validate
from explorer.domain import ChunkId, ConfigurationError
from explorer.models.embedding import EncoderSpec
from explorer.models.reference import TextKind

MANIFEST = "manifest.json"
"""The name of the manifest in the folder of the shards."""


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


def _write_to_disk(path: Path, content: bytes) -> None:
    # On the disk before the export renames its folder, so that a power cut cannot leave
    # a folder `in/` with an empty file.
    with path.open("wb") as file:
        file.write(content)
        file.flush()
        os.fsync(file.fileno())
