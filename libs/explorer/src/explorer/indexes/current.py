"""The current build of each index spec, which a searcher looks up when its setup loads."""

from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from explorer.db.connection import borrow_connection
from explorer.domain import ConfigurationError
from explorer.indexes import dense
from explorer.indexes.builders import INDEX_BUILDER
from explorer.indexes.builds import find_current_build
from explorer.registry import Registry


class CurrentBuilds:
    """Looks up the current build of an index spec in PostgreSQL and opens an index over it.

    Each call of `find_dense_index` reads `indexes.builds` again, so it finds a build that
    became current after the instance was made.

    With `exact` every `DenseIndex` compares the query with all its entries instead of
    using HNSW, which gives the same ranking on every run at the cost of time.
    """

    def __init__(
        self,
        pool: ConnectionPool[Connection[TupleRow]],
        registry: Registry,
        *,
        exact: bool = False,
    ) -> None:
        self._pool = pool
        self._registry = registry
        self._exact = exact

    def find_dense_index(self, name: str) -> dense.DenseIndex:
        """Return the `DenseIndex` over the current build of the spec `name`.

        Raises:
            ConfigurationError: The spec has no finished build, or its builder is not the one
                whose entries `DenseIndex` reads.
        """
        with borrow_connection(self._pool, "cannot read the index builds") as connection:
            current = find_current_build(connection, name)
        if current is None:
            raise ConfigurationError(f"index spec {name} has no finished build")
        builder = current.spec.builder
        if self._registry.get(INDEX_BUILDER, builder).load() is not dense.FACTORY:
            raise ConfigurationError(
                f"index spec {name} has the builder {builder}, not a dense one"
            )
        source = f"index spec {name} of build {current.build_id}"
        params = dense.FACTORY.check(current.spec.params, source)
        return dense.DenseIndex(
            self._pool, current.build_id, current.manifest, params.encoder.spec, exact=self._exact
        )
