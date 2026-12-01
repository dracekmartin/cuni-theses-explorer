"""The builds of index specs in the table `indexes.builds`, each with its manifest.

A build is one built instance of an index spec. Its builder keeps the entries in the schema
that `schema_of_build` names and writes the manifest after each finished run. The current
build of a spec is its newest build with a manifest, so a new build replaces the old one
only after its first run has finished.
"""

from dataclasses import dataclass

from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb
from pydantic import AwareDatetime, Field

from explorer.config import ConfigModel, validate
from explorer.db.connection import passing_failures
from explorer.db.locks import INDEX_BUILD_LOCK
from explorer.domain import ConfigurationError
from explorer.indexes.specs import IndexSpec
from explorer.models.reference import ReferenceOutputs


class Manifest(ConfigModel):
    """A summary of a build after its last finished run, as JSON in `indexes.builds.manifest`."""

    # 1 after the first finished run, then one more after each finished run that found the
    # entries changed since the last manifest, also by a run that stopped or died before it.
    # A run changes the entries before it saves the next revision, so the same revision
    # means the same entries only while no run of the builder works on the build.
    revision: int = Field(ge=1)
    # The id of the newest snapshot of the catalog when the run started. The chunks of the
    # build can lag behind it, because the chunker follows the catalog in its own runs.
    snapshot: int
    # The numbers of chunks and of theses with an entry in the build after the run.
    chunks: int
    theses: int
    # The name of the computer that ran the build.
    host: str
    finished_at: AwareDatetime
    # The vectors that the encoder of a dense build gave the reference texts during the run.
    # The encoder that embeds queries for the build has to pass `check_reference_outputs`
    # against them.
    reference_outputs: ReferenceOutputs | None = None
    # Where vectors of the build were computed outside the program that ran it, such as
    # a job on the cluster. Later runs keep it, and None means that a model in that program
    # computed all of them.
    vectors_from: str | None = None


@dataclass(frozen=True, slots=True)
class IndexBuild:
    """A build that search reads, by its id and the revision of its entries.

    A fingerprint of a setup that records both changes with every finished run that changes
    the entries of the build.
    """

    build_id: int
    revision: int


@dataclass(frozen=True, slots=True)
class CurrentBuild:
    """The current build of an index spec, with the spec it started with and its manifest."""

    build_id: int
    spec: IndexSpec
    manifest: Manifest

    @property
    def index_build(self) -> IndexBuild:
        return IndexBuild(self.build_id, self.manifest.revision)


def schema_of_build(build_id: int) -> str:
    """Return the name of the schema with the entries of a build, such as `index_7`."""
    return f"index_{build_id}"


def find_or_start_build(connection: Connection[TupleRow], spec: IndexSpec) -> int:
    """Return the id of the newest build of `spec`, or of a new build when the spec has none.

    Raises:
        ConfigurationError: The newest build started with another builder or other
            parameters under the same name.
    """
    with passing_failures(connection, "cannot start an index build"), connection.transaction():
        # Two runs that find no build of a spec at once would otherwise start two builds.
        connection.execute(
            "SELECT pg_advisory_xact_lock(%s, hashtext(%s))", (INDEX_BUILD_LOCK, spec.name)
        )
        row = connection.execute(
            "SELECT id, settings FROM indexes.builds WHERE spec = %s ORDER BY id DESC LIMIT 1",
            (spec.name,),
        ).fetchone()
        if row is None:
            return _insert_build(connection, spec)
    build_id, settings = row
    if settings != _settings_of(spec):
        raise ConfigurationError(
            f"index spec {spec.name} differs from its build {build_id}, give it a new name"
        )
    return build_id


def start_build(connection: Connection[TupleRow], spec: IndexSpec) -> int:
    """Return the id of a new build of `spec`, which becomes current when its first run ends."""
    with passing_failures(connection, "cannot start an index build"):
        return _insert_build(connection, spec)


def save_manifest(connection: Connection[TupleRow], build_id: int, manifest: Manifest) -> None:
    """Replace the manifest of a build.

    The current build of a spec is its newest build with a manifest, so the first manifest
    of a build makes it current unless a newer build of the spec already has one.

    Raises:
        ValueError: No build has the id `build_id`.
    """
    with passing_failures(connection, "cannot save the manifest of an index build"):
        saved = connection.execute(
            "UPDATE indexes.builds SET manifest = %s WHERE id = %s",
            (Jsonb(manifest.model_dump(mode="json")), build_id),
        ).rowcount
    if saved == 0:
        raise ValueError(f"no index build has the id {build_id}")


def find_manifest(connection: Connection[TupleRow], build_id: int) -> Manifest | None:
    """Return the manifest of a build, or None before its first finished run or for no build."""
    with passing_failures(connection, "cannot read the manifest of an index build"):
        row = connection.execute(
            "SELECT manifest FROM indexes.builds WHERE id = %s", (build_id,)
        ).fetchone()
    if row is None or row[0] is None:
        return None
    return validate(Manifest, row[0], f"the manifest of index build {build_id}")


def find_current_build(connection: Connection[TupleRow], name: str) -> CurrentBuild | None:
    """Return the newest build of the spec `name` that has a manifest, or None if none has."""
    with passing_failures(connection, "cannot read the index builds"):
        row = connection.execute(
            "SELECT id, settings, manifest FROM indexes.builds"
            " WHERE spec = %s AND manifest IS NOT NULL ORDER BY id DESC LIMIT 1",
            (name,),
        ).fetchone()
    if row is None:
        return None
    build_id, settings, manifest = row
    source = f"the manifest of index build {build_id}"
    return CurrentBuild(
        build_id,
        validate(IndexSpec, {"name": name, **settings}, source),
        validate(Manifest, manifest, source),
    )


def _insert_build(connection: Connection[TupleRow], spec: IndexSpec) -> int:
    row = connection.execute(
        "INSERT INTO indexes.builds (spec, settings) VALUES (%s, %s) RETURNING id",
        (spec.name, Jsonb(_settings_of(spec))),
    ).fetchone()
    if row is None:
        raise AssertionError("INSERT ... RETURNING returned no row")
    return row[0]


def _settings_of(spec: IndexSpec) -> dict[str, object]:
    # The dump holds the parameters too, because pydantic dumps the extra keys of a model.
    return spec.model_dump(mode="json", exclude={"name"})
