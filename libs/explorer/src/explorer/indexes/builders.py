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
from explorer.models.embedding import EncoderCache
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

    A builder writes in batches, each in one transaction, and a batch can end inside
    a version. A run can stop between two batches, and the next run continues from the
    changes that are left. Two runs of one build at once would write the same entries, so
    the caller runs one at a time, as the lock of a batch command does.
    """

    def load_models(self, encoders: EncoderCache) -> None:
        """Create the encoders that `build` uses, which loads their models and checks them.

        A program calls it before its run starts, so that a model whose reference outputs
        differ stops the program before it changes anything. A builder without a model does
        nothing.

        Raises:
            ConfigurationError: An encoder of the spec is unknown, has wrong parameters or
                fails its reference outputs.
            Unavailable: The model of an encoder cannot be loaded.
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
        encoders: EncoderCache,
        stopping: Callable[[], bool],
        counts: Counter[str],
    ) -> bool:
        """Apply `changes` to the build and return False when `stopping` ended the run early.

        After the last change the builder saves the manifest of the build with the snapshot
        of `changes` through `save_manifest`. Without a snapshot it saves none.
        `encoders` gives the encoder that a spec names. `counts` grows with what the run did.

        Raises:
            ConfigurationError: The encoder of the spec gives other vectors than when the
                build started.
        """
        ...


INDEX_BUILDER = Kind[IndexBuilder]("index_builder")
"""The kind of index builders in the registry, such as `index.dense.v1`."""
