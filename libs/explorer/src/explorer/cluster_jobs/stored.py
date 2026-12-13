"""The vectors of a finished embedding job, as an encoder that an index build can use.

An index builder hands its encoder only texts, so `StoredVectorsEncoder` finds the vector
of a text by its kind and its hash. Every shard ends with the reference texts. The encoder
gives their vectors from the first shard, so a new build takes its reference outputs from
the GPU that embedded it, and the vectors of the other shards have to match them. A chunk
of a thesis that came or changed after the export gets its vector from the model of the
deployment, which has to give the reference texts the same vectors. The vectors stay in
memory in half precision: about 2 GB for 964,719 chunks of dimension 1024, and about
230 MB more for the rows of their texts.
"""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from psycopg import Connection
from psycopg.rows import TupleRow

from explorer.cluster_jobs.shards import (
    INPUT,
    OUTPUT,
    VectorOrigin,
    hash_text,
    read_export_manifest,
    read_shard_vectors,
)
from explorer.config import validate
from explorer.domain import ConfigurationError, VersionKey
from explorer.indexes.dense import DenseParams
from explorer.indexes.specs import IndexSpec
from explorer.models.embedding import EmbeddingProvider, Vectors
from explorer.models.reference import (
    SAME,
    TextKind,
    check_reference_outputs,
    compute_reference_outputs,
)
from explorer.texts.chunker import read_version


class StoredVectorsEncoder:
    """Gives each text the vector that a job computed for it, by its kind and its hash.

    A text that the export did not hold gets its vector from the model that `with_model`
    added, and the model loads when the first such text comes. Without a model such a text
    raises `ConfigurationError`.
    """

    def __init__(
        self,
        rows: Mapping[tuple[TextKind, str], int],
        vectors: NDArray[np.float16],
        load_model: Callable[[], EmbeddingProvider] | None = None,
        counts: Counter[str] | None = None,
    ) -> None:
        self._rows = rows
        self._vectors = vectors
        self._load_model = load_model
        self._model: EmbeddingProvider | None = None
        self._counts = Counter[str]() if counts is None else counts

    @property
    def dimension(self) -> int:
        return self._vectors.shape[1]

    def embed_queries(self, texts: Sequence[str]) -> Vectors:
        return self._find("query", texts)

    def embed_chunks(self, texts: Sequence[str]) -> Vectors:
        return self._find("chunk", texts)

    def holds(self, kind: TextKind, text: str) -> bool:
        """Return whether the job embedded `text` as a text of `kind`."""
        return (kind, hash_text(text)) in self._rows

    def with_model(
        self, load_model: Callable[[], EmbeddingProvider], counts: Counter[str]
    ) -> "StoredVectorsEncoder":
        """Return this encoder with a model for the texts that the export does not hold.

        `load_model` runs on the first call of `model`. `counts` grows by the texts that the
        model embeds, under `texts_embedded_by_the_model`.
        """
        return StoredVectorsEncoder(self._rows, self._vectors, load_model, counts)

    def model(self) -> EmbeddingProvider:
        """Return the model for the texts that the export does not hold, loaded on the first call.

        One build then holds vectors of the job and of the model, so the model has to give
        the reference texts the vectors that the job gave them.

        Raises:
            ConfigurationError: The encoder has no model, the model gives a reference text
                another vector than the job, or `load_model` raises it.
        """
        if self._model is None:
            if self._load_model is None:
                raise ConfigurationError("no model for the texts that the export does not hold")
            model = self._load_model()
            # The vectors of the job alone, so a reference text missing from the export
            # does not ask for the model that is being checked.
            of_job = compute_reference_outputs(StoredVectorsEncoder(self._rows, self._vectors))
            check_reference_outputs(model, of_job, "the model of the deployment")
            self._model = model
        return self._model

    def _find(self, kind: TextKind, texts: Sequence[str]) -> Vectors:
        rows = [self._rows.get((kind, hash_text(text))) for text in texts]
        held = [(index, row) for index, row in enumerate(rows) if row is not None]
        missing = [index for index, row in enumerate(rows) if row is None]
        found: Vectors = np.empty((len(texts), self.dimension), dtype=np.float32)
        if held:
            stored = self._vectors[[row for _, row in held]].astype(np.float32)
            # Half precision moves the norm a little, and every vector has norm 1.
            found[[index for index, _ in held]] = stored / np.linalg.norm(
                stored, axis=1, keepdims=True
            )
        if missing:
            if self._load_model is None:
                raise ConfigurationError(
                    f"a {kind} that the export does not hold, export the chunks again"
                )
            model = self.model()
            embed = model.embed_queries if kind == "query" else model.embed_chunks
            found[missing] = embed([texts[index] for index in missing])
            self._counts["texts_embedded_by_the_model"] += len(missing)
        return found


@dataclass(frozen=True, slots=True)
class StoredVectors:
    """The vectors of one run folder, with the index spec of its export and their origin."""

    spec: IndexSpec
    encoder: StoredVectorsEncoder
    # One line for `vectors_from` in the manifest of the build, with every job, node, GPU,
    # driver and torch that embedded a shard, such as "embed.bge-m3.v1 in 193 shards of v1,
    # job 39700001 on uk-g6-05, NVIDIA L40S, driver 615.71.09, torch 2.14.1+cu126".
    origin: str


def load_stored_vectors(run_folder: Path) -> StoredVectors:
    """Return the vectors of every shard in `run_folder/out` with the spec of the export.

    Raises:
        ConfigurationError: The export or the vectors of a shard are missing or damaged,
            the vectors of a shard belong to another export or another encoder, or its
            reference texts got other vectors than in the first shard, as when a part of
            the shards was embedded by another version of the model or its libraries.
    """
    manifest = read_export_manifest(run_folder / INPUT)
    folder = run_folder / OUTPUT
    rows: dict[tuple[TextKind, str], int] = {}
    vectors: NDArray[np.float16] | None = None
    origins: list[VectorOrigin] = []
    total = sum(shard.texts for shard in manifest.shards)
    start = 0
    for number, shard in enumerate(manifest.shards):
        description, shard_vectors = read_shard_vectors(folder, number)
        if (description.shard_sha256, description.encoder) != (shard.sha256, manifest.encoder):
            raise ConfigurationError(
                f"{folder}: shard {number} has vectors of another export or encoder"
            )
        if vectors is None:
            vectors = np.empty((total, shard_vectors.shape[1]), dtype=np.float16)
        vectors[start : start + len(shard_vectors)] = shard_vectors
        for row, (chunk_id, kind, text_hash) in enumerate(description.keys):
            first = rows.setdefault((kind, text_hash), start + row)
            if chunk_id is None and first != start + row:
                _check_reference_vector(vectors[first], shard_vectors[row], folder, number)
        start += len(shard_vectors)
        origins.append(description.origin)
    if vectors is None:
        raise ConfigurationError(f"{run_folder}: the export has no shards")
    origin = _describe_origin(manifest.encoder.name, len(manifest.shards), run_folder, origins)
    return StoredVectors(manifest.spec, StoredVectorsEncoder(rows, vectors[:start]), origin)


@dataclass(frozen=True, slots=True)
class ChunksOutsideExport:
    """The chunks of the versions to add that the export does not hold.

    `chunks` of them lie in `versions` of the `versions_to_add`.
    """

    chunks: int
    versions: int
    versions_to_add: int


def count_chunks_outside_export(
    connection: Connection[TupleRow],
    stored: StoredVectors,
    versions: Sequence[VersionKey],
    stopping: Callable[[], bool],
) -> ChunksOutsideExport | None:
    """Return how many chunks of `versions` the export does not hold, or None when stopped.

    These are the chunks of theses that came or changed after the export, and the model of
    the deployment embeds them. The count comes before the build, because on a machine
    without a GPU an export that is much older than the chunks costs hours of embedding.
    A version that a stopped build already added counts as well, since the count does not
    look into the build. `stopping` is asked before each version, so Ctrl+C does not wait
    for the whole count.
    """
    chunking = validate(DenseParams, stored.spec.params, f"index spec {stored.spec.name}").chunking
    chunks = 0
    missing = 0
    for thesis_id, version in versions:
        if stopping():
            return None
        chunked = read_version(connection, chunking, thesis_id, version)
        texts = () if chunked is None else chunked.chunks
        outside = sum(1 for chunk in texts if not stored.encoder.holds("chunk", chunk.text))
        if outside:
            chunks += outside
            missing += 1
    return ChunksOutsideExport(chunks, missing, len(versions))


def _check_reference_vector(
    first: NDArray[np.float16], later: Vectors, folder: Path, number: int
) -> None:
    stored = first.astype(np.float32)
    cosine = float(np.dot(stored, later) / np.linalg.norm(stored))
    if not cosine >= SAME:
        raise ConfigurationError(
            f"{folder}: shard {number} gives a reference text a vector with a cosine of"
            f" {cosine:.4f} to the first shard, embed the shards with one model again"
        )


def _describe_origin(
    encoder: str, shards: int, run_folder: Path, origins: Sequence[VectorOrigin]
) -> str:
    def listed(values: set[str]) -> str:
        return ", ".join(sorted(values)) or "unknown"

    jobs = listed({origin.job for origin in origins if origin.job is not None})
    nodes = listed({origin.node for origin in origins})
    gpus = listed({gpu for origin in origins for gpu in origin.gpus})
    drivers = listed({origin.driver for origin in origins if origin.driver is not None})
    torches = listed({origin.torch for origin in origins if origin.torch is not None})
    return (
        f"{encoder} in {shards} shards of {run_folder.resolve().name}, job {jobs} on {nodes},"
        f" {gpus}, driver {drivers}, torch {torches}"
    )
