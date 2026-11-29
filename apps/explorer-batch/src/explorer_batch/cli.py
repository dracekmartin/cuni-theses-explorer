"""The program explorer-batch: batch work for cron and for jobs on the cluster."""

import logging
import os
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from explorer.catalog.scope import read_scope
from explorer.catalog.sync import synchronize
from explorer.catalog.texts import list_body_texts
from explorer.db.connection import connect
from explorer.db.migrations import migrate
from explorer.deployment import Deployment, LoggingConfig, load_deployment, relative_path
from explorer.domain import ConfigurationError, ThesisId, Unavailable
from explorer.harvest.dspace import DspaceClient
from explorer.texts.chunker import chunk_texts
from explorer.texts.chunking import load_chunking
from explorer.texts.extractor import extract_texts
from explorer.texts.storage import TextStorage
from explorer_batch.batch import EXIT_CONFIGURATION, EXIT_LATER, batch_run

__all__ = ["EXIT_CONFIGURATION", "EXIT_LATER", "app", "main"]

# A pretty traceback lists local variables, among them secrets and texts of theses.
app = typer.Typer(no_args_is_help=True, add_completion=False, pretty_exceptions_enable=False)
db_app = typer.Typer(no_args_is_help=True, help="The database of the catalog and the indexes.")
app.add_typer(db_app, name="db")


@dataclass(frozen=True, slots=True)
class _Options:
    config: Path | None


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
    ctx.obj = _Options(config)


@db_app.command("migrate")
def db_migrate(ctx: typer.Context) -> None:
    """Apply the migrations that the database lacks."""
    deployment = _start_command(ctx)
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
    deployment = _start_command(ctx)
    scope = _scope(ctx, deployment)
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
    deployment = _start_command(ctx)
    scope = _scope(ctx, deployment)
    storage = TextStorage(_files(ctx, deployment))
    with (
        batch_run(deployment, "extract") as run,
        DspaceClient(deployment.config.dspace, wait=run.stop.wait) as client,
    ):
        texts = list_body_texts(run.connection, scope)
        run.finished = extract_texts(client, storage, texts, run.stop.is_set, run.counts)


@app.command("chunk")
def chunk(ctx: typer.Context) -> None:
    """Split the stored texts into the chunks of every chunking of the deployment."""
    deployment = _start_command(ctx)
    scope = _scope(ctx, deployment)
    storage = TextStorage(_files(ctx, deployment))
    option = _options(ctx).config
    chunkings = [
        load_chunking(relative_path(option, os.environ, path))
        for path in deployment.config.chunkings
    ]
    if not chunkings:
        raise ConfigurationError("the deployment names no chunking in chunkings")
    with batch_run(deployment, "chunk") as run:
        texts = list_body_texts(run.connection, scope)
        run.finished = all(
            chunk_texts(run.connection, chunking, storage, texts, run.stop.is_set, run.counts)
            for chunking in chunkings
        )


def main() -> None:
    """Run the program and turn the failures that its caller reacts to into exit codes."""
    try:
        app()
    except ConfigurationError as err:
        _exit(EXIT_CONFIGURATION, f"configuration error: {err}")
    except Unavailable as err:
        _exit(EXIT_LATER, f"unavailable, run again later: {err}")


def _options(ctx: typer.Context) -> _Options:
    options = ctx.find_object(_Options)
    if options is None:
        raise TypeError("the main command did not store its options")
    return options


def _start_command(ctx: typer.Context) -> Deployment:
    deployment = load_deployment(_options(ctx).config, os.environ)
    _configure_logging(deployment.config.logging)
    return deployment


def _scope(ctx: typer.Context, deployment: Deployment) -> frozenset[ThesisId] | None:
    scope = deployment.config.scope
    if scope is None:
        return None
    return read_scope(relative_path(_options(ctx).config, os.environ, scope))


def _files(ctx: typer.Context, deployment: Deployment) -> Path:
    files = deployment.config.files
    if files is None:
        raise ConfigurationError("the deployment names no folder in files")
    return relative_path(_options(ctx).config, os.environ, files)


def _configure_logging(config: LoggingConfig) -> None:
    logging.basicConfig(
        level=config.level,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _exit(code: int, message: str) -> NoReturn:
    typer.echo(message, err=True)
    sys.exit(code)
