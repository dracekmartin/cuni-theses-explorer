"""The program explorer-batch: batch work for cron and for jobs on the cluster."""

import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from explorer.catalog.sync import synchronize
from explorer.catalog.texts import list_body_texts
from explorer.cluster_jobs.stored import check_export_covers, load_stored_vectors
from explorer.db.connection import connect, set_index_build_limits
from explorer.db.migrations import migrate
from explorer.domain import ConfigurationError, Unavailable
from explorer.harvest.dspace import DspaceClient
from explorer.indexes.builders import INDEX_BUILDER
from explorer.indexes.builds import find_or_start_build
from explorer.indexes.specs import load_index_spec
from explorer.models.embedding import EmbeddingProvider, EncoderCache
from explorer.registrations import builtin_registry
from explorer.stopping import EXIT_CONFIGURATION, EXIT_LATER
from explorer.texts.chunker import chunk_texts
from explorer.texts.chunking import load_chunking
from explorer.texts.extractor import extract_texts
from explorer.texts.storage import TextStorage
from explorer_batch.batch import MainOptions, batch_run, configure_logging, start_command
from explorer_batch.embed import build_embed_app

__all__ = ["EXIT_CONFIGURATION", "EXIT_LATER", "app", "main"]

# A pretty traceback lists local variables, among them secrets and texts of theses.
app = typer.Typer(no_args_is_help=True, add_completion=False, pretty_exceptions_enable=False)
db_app = typer.Typer(
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    help="The database of the catalog and the indexes.",
)
app.add_typer(db_app, name="db")
index_app = typer.Typer(
    no_args_is_help=True, pretty_exceptions_enable=False, help="The builds of the index specs."
)
app.add_typer(index_app, name="index")
app.add_typer(build_embed_app(start_command, configure_logging), name="embed")


@app.callback()
def start(
    ctx: typer.Context,
    config: Annotated[
        Path | None,
        typer.Option(help="The deployment configuration, otherwise EXPLORER_CONFIG."),
    ] = None,
) -> None:
    """Batch work over the catalog, the texts and the indexes."""
    # Loaded by the command, so that --help of a command works without a configuration.
    ctx.obj = MainOptions(config)


@db_app.command("migrate")
def db_migrate(ctx: typer.Context) -> None:
    """Apply the migrations that the database lacks."""
    deployment = start_command(ctx)
    database = deployment.config.database
    with connect(database, deployment.secrets.database_password) as connection:
        applied = migrate(connection)
    typer.echo(f"applied {len(applied)} migration(s)")


@app.command("sync")
def sync(
    ctx: typer.Context,
    *,
    full: Annotated[
        bool,
        typer.Option(
            "--full",
            help="Read every record, withdraw the theses that OAI no longer lists and check"
            " the pages of the theses in scope.",
        ),
    ] = False,
    since: Annotated[
        datetime | None,
        typer.Option(
            "--from",
            formats=["%Y-%m-%d", "%Y-%m-%dT%H:%M:%S"],
            help="Read the records changed since this time in UTC, instead of since the end"
            " of the last harvest.",
        ),
    ] = None,
) -> None:
    """Bring the catalog in step with DSpace, continuing a stopped run."""
    if full and since is not None:
        raise typer.BadParameter("--full reads every record, it takes no --from")
    deployment = start_command(ctx)
    scope = deployment.read_scope()
    with (
        batch_run(deployment, "sync") as run,
        DspaceClient(deployment.config.dspace, wait=run.stop.wait) as client,
    ):
        run.finished = synchronize(
            run.connection,
            client,
            run.run,
            run.stop.is_set,
            run.counts,
            full=full,
            since=None if since is None else since.replace(tzinfo=UTC),
            scope=scope,
        )


@app.command("extract")
def extract(ctx: typer.Context) -> None:
    """Store the texts of the public theses in scope and delete the texts nobody needs."""
    deployment = start_command(ctx)
    scope = deployment.read_scope()
    storage = TextStorage(deployment.require_files())
    with (
        batch_run(deployment, "extract") as run,
        DspaceClient(deployment.config.dspace, wait=run.stop.wait) as client,
    ):
        texts = list_body_texts(run.connection, scope)
        run.finished = extract_texts(client, storage, texts, run.stop.is_set, run.counts)


@app.command("chunk")
def chunk(ctx: typer.Context) -> None:
    """Split the stored texts into the chunks of every chunking of the deployment."""
    deployment = start_command(ctx)
    scope = deployment.read_scope()
    storage = TextStorage(deployment.require_files())
    chunkings = [load_chunking(path) for path in deployment.config.chunkings]
    if not chunkings:
        raise ConfigurationError("the deployment names no chunking in chunkings")
    with batch_run(deployment, "chunk") as run:
        texts = list_body_texts(run.connection, scope)
        run.finished = all(
            chunk_texts(run.connection, chunking, storage, texts, run.stop.is_set, run.counts)
            for chunking in chunkings
        )


@index_app.command("build")
def index_build(
    ctx: typer.Context,
    vectors: Annotated[
        Path | None,
        typer.Option(
            help="A run folder of explorer-batch embed run. Builds the index spec of its"
            " export from its vectors, instead of the specs of the deployment.",
        ),
    ] = None,
) -> None:
    """Bring the builds of the index specs of the deployment in step with their chunks.

    A stopped run leaves the rest of the current spec and the specs after it to the next run.
    """
    deployment = start_command(ctx)
    stored = None if vectors is None else load_stored_vectors(vectors)
    deployment_specs = [load_index_spec(path) for path in deployment.config.index_specs]
    if stored is None:
        specs = deployment_specs
    elif stored.spec.name in {spec.name for spec in deployment_specs}:
        # Its build gets the vectors of the model in every run without --vectors.
        raise ConfigurationError(
            f"the deployment builds index spec {stored.spec.name} with its model,"
            " export with an index spec of its own for vectors from the cluster"
        )
    else:
        specs = [stored.spec]
    if not specs:
        raise ConfigurationError("the deployment names no index spec in index_specs")
    registry = builtin_registry()
    builders = [
        registry.get(INDEX_BUILDER, spec.builder).load().create(spec.params, f"index {spec.name}")
        for spec in specs
    ]
    cache = EncoderCache(registry, deployment.config.models.device)
    if stored is None:
        encoders = [None if b.encoder is None else cache.get(b.encoder) for b in builders]
    else:
        encoders: list[EmbeddingProvider | None] = [stored.encoder]
    with batch_run(deployment, "index build") as run:
        set_index_build_limits(run.connection, deployment.config.database)
        for spec, builder, encoder in zip(specs, builders, encoders, strict=True):
            if run.stop.is_set():
                run.finished = False
                return
            build_id = find_or_start_build(run.connection, spec)
            changes = builder.find_changes(run.connection, build_id)
            if stored is not None:
                check_export_covers(run.connection, stored, changes.add)
            stopping = run.stop.is_set
            # Only a run that adds vectors names their origin, the manifest keeps it otherwise.
            origin = None if stored is None or not changes.add else stored.origin
            if not builder.build(
                run.connection,
                build_id,
                changes,
                encoder,
                stopping,
                run.counts,
                vectors_from=origin,
            ):
                run.finished = False
                return


def main() -> None:
    """Run the program and turn the failures that its caller reacts to into exit codes."""
    try:
        app()
    except ConfigurationError as err:
        _exit(EXIT_CONFIGURATION, f"configuration error: {err}")
    except Unavailable as err:
        _exit(EXIT_LATER, f"unavailable, run again later: {err}")


def _exit(code: int, message: str) -> NoReturn:
    typer.echo(message, err=True)
    sys.exit(code)
