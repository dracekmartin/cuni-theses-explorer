"""The frame of a batch command: its deployment, logging, run in the catalog and stop flag."""

import logging
import os
import sys
from collections import Counter
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import typer

from explorer.catalog.runs import Outcome, Run, finish_run, start_run
from explorer.db.connection import DatabaseConnection, connect
from explorer.db.migrations import check_schema
from explorer.deployment import Deployment, LoggingConfig, load_deployment
from explorer.domain import ExplorerError, Unavailable
from explorer.stopping import EXIT_LATER, StopFlag, stop_on_signals

_logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class MainOptions:
    """The options of the main command, which it leaves in the context for `start_command`."""

    config: Path | None


def start_command(ctx: typer.Context) -> Deployment:
    """Load the deployment of a command and configure logging by it.

    The deployment file is `--config` of the main command, otherwise the variable
    `EXPLORER_CONFIG`, and `ConfigurationError` comes when neither names one.
    """
    options = ctx.find_object(MainOptions)
    if options is None:
        raise TypeError("the main command did not store its options")
    deployment = load_deployment(options.config, os.environ)
    configure_logging(deployment.config.logging)
    return deployment


def configure_logging(config: LoggingConfig) -> None:
    """Send the logs of the program to stderr from the level of `config`.

    Only the first call in a process counts, because `logging.basicConfig` leaves a logger
    that already has a handler as it is.
    """
    logging.basicConfig(
        level=config.level,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


@dataclass(slots=True)
class BatchRun:
    """A run of a batch command in progress, with what it counts."""

    connection: DatabaseConnection
    run: Run
    stop: StopFlag
    counts: Counter[str] = field(default_factory=Counter[str])
    # The command sets False when the stop flag ended it before its work was done.
    finished: bool = True


@contextmanager
def batch_run(deployment: Deployment, command: str) -> Generator[BatchRun]:
    """Record a run of a command and turn SIGTERM and Ctrl+C into its stop flag.

    The database has to have the migrations of this program, and no other run of the
    command may be in progress. A run left unfinished exits with `EXIT_LATER`, so that
    a later run continues it.
    """
    database = deployment.config.database
    with connect(database, deployment.secrets.database_password) as connection:
        check_schema(connection)
        state = BatchRun(connection, start_run(connection, command), StopFlag())
        with stop_on_signals(state.stop):
            try:
                yield state
            except BaseException as err:
                stopped = state.stop.is_set() and isinstance(err, Unavailable)
                _record_failure(state, Outcome.STOPPED if stopped else Outcome.FAILED)
                raise
        outcome = Outcome.DONE if state.finished else Outcome.STOPPED
        finish_run(connection, state.run, outcome, state.counts)
    counted = ", ".join(f"{name} {count}" for name, count in sorted(state.counts.items()))
    typer.echo(f"{command}: {outcome}" + (f", {counted}" if counted else ""))
    if not state.finished:
        typer.echo("stopped before the end, run the command again to continue", err=True)
        raise typer.Exit(EXIT_LATER)


def _record_failure(state: BatchRun, outcome: Outcome) -> None:
    try:
        finish_run(state.connection, state.run, outcome, state.counts)
    except ExplorerError as err:
        # The next run closes this one as interrupted, and the original error matters more.
        _logger.warning("cannot record the end of run %d: %s", state.run.id, err)
