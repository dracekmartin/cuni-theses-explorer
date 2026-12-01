"""The interface of index builders and their kind in the registry.

An index spec names its builder in `builder`. A builder keeps one build of the spec in step
with the chunks of a chunking, which the chunker keeps in step with the catalog: what the
chunker deleted, the builder deletes from the build too.
"""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from psycopg import Connection
from psycopg.rows import TupleRow

from explorer.domain import VersionKey
from explorer.models.embedding import EmbeddingProvider, EncoderSpec
from explorer.registry import Kind


@dataclass(frozen=True, slots=True)
class IndexChanges:
    """The versions that one run of a builder adds to a build and removes from it.

    Both are sorted. `snapshot` is the id of the newest snapshot of the catalog when the
    builder looked for the changes, None before the first harvest has finished. The chunks
    can lag behind that snapshot, because the chunker follows the catalog only in its own
    runs.
    """

    add: tuple[VersionKey, ...]
    remove: tuple[VersionKey, ...]
    snapshot: int | None


class IndexBuilder(Protocol):
    """Keeps the entries of one index build in step with the chunks of its chunking.

    A builder works in units, each in one transaction, such as a batch of entries that can
    end inside a version, or the HNSW index of the vectors after the last batch of a new
    dense build. A run can stop between two units, and the next run continues with the units
    that are left. Two runs of one build at once would write the same entries, so the caller
    runs one at a time, as the lock of a batch command does.
    """

    @property
    def encoder(self) -> EncoderSpec | None:
        """Return the encoder whose vectors the build holds, or None for a builder without.

        A caller that runs this encoder in its program creates it with `EncoderCache` before
        it starts the run, so that a model whose reference outputs differ stops the program
        before it changes anything.
        """
        ...

    def find_changes(self, connection: Connection[TupleRow], build_id: int) -> IndexChanges:
        """Return the versions whose chunks the build lacks and those whose chunks are gone.

        A version that a stopped run added only in part is among the versions to add.

        Raises:
            ConfigurationError: The chunking of the spec has no chunks, because the chunker
                never ran for it.
        """
        ...

    def build(
        self,
        connection: Connection[TupleRow],
        build_id: int,
        changes: IndexChanges,
        encoder: EmbeddingProvider | None,
        stopping: Callable[[], bool],
        counts: Counter[str],
        *,
        vectors_from: str | None = None,
    ) -> bool:
        """Apply `changes` to the build and return False when `stopping` ended the run early.

        After the last change the builder saves the manifest of the build with the snapshot
        of `changes` through `save_manifest`. Without a snapshot it saves none. `counts`
        grows with what the run did.

        `encoder` embeds the chunks, and it is None only for a builder whose `encoder` is
        None. It is the encoder that `self.encoder` names, or one that reads vectors computed
        elsewhere, and `vectors_from` then says where, for the manifest. Such an encoder has
        to give the vectors of the model that `self.encoder` names, and it has to embed the
        reference texts of `explorer.models.reference` as queries and as chunks, because the
        builder computes the reference outputs of a new build with it and checks it against
        them in later runs. A new build cannot tell which model gave its first vectors, so it
        trusts the encoder that it gets.

        Raises:
            ConfigurationError: The encoder gives other vectors than when the build started.
        """
        ...


INDEX_BUILDER = Kind[IndexBuilder]("index_builder")
"""The kind of index builders in the registry, such as `index.dense.v1`."""
