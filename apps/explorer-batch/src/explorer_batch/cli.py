"""The program explorer-batch: batch work for cron and for jobs on the cluster."""

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from explorer.db.connection import connect
from explorer.db.migrations import migrate
from explorer.deployment import Deployment, LoggingConfig, load_deployment
from explorer.domain import ConfigurationError, Unavailable

# From sysexits: a later run can succeed, or the configuration has to change first.
EXIT_LATER = 75
EXIT_CONFIGURATION = 78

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


def main() -> None:
    """Run the program and turn the failures that its caller reacts to into exit codes."""
    try:
        app()
    except ConfigurationError as err:
        _exit(EXIT_CONFIGURATION, f"configuration error: {err}")
    except Unavailable as err:
        _exit(EXIT_LATER, f"unavailable, run again later: {err}")


def _start_command(ctx: typer.Context) -> Deployment:
    options = ctx.find_object(_Options)
    if options is None:
        raise TypeError("the main command did not store its options")
    deployment = load_deployment(options.config, os.environ)
    _configure_logging(deployment.config.logging)
    return deployment


def _configure_logging(config: LoggingConfig) -> None:
    logging.basicConfig(
        level=config.level,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _exit(code: int, message: str) -> NoReturn:
    typer.echo(message, err=True)
    sys.exit(code)
