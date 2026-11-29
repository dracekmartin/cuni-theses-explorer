"""The frame of a batch command: its run in the catalog, the stop flag and the exit codes."""

import logging
import signal
import time
from collections import Counter
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import FrameType

import typer

from explorer.catalog.runs import Outcome, Run, finish_run, start_run
from explorer.db.connection import DatabaseConnection, connect
from explorer.db.migrations import check_schema
from explorer.deployment import Deployment
from explorer.domain import ExplorerError, Unavailable

# From sysexits: a later run can succeed, or the configuration has to change first.
EXIT_LATER = 75
EXIT_CONFIGURATION = 78

_logger = logging.getLogger(__name__)
_SIGNALS = (signal.SIGTERM, signal.SIGINT)
# A waiting command looks at the flag this often.
_TICK_SECONDS = 0.1


class StopFlag:
    """Set by SIGTERM or Ctrl+C. A command looks at it between its units of work.

    It is a plain attribute rather than `threading.Event`, whose `set` takes a lock that the
    interrupted code of the same thread may hold.
    """

    def __init__(self) -> None:
        self._set = False

    def set(self) -> None:
        """Ask the command to stop after its units in progress."""
        self._set = True

    def is_set(self) -> bool:
        """Return whether the command has to stop."""
        return self._set

    def wait(self, seconds: float) -> bool:
        """Wait the given seconds, shorter when the flag is set, and return the flag."""
        deadline = time.monotonic() + seconds
        while not self._set and (left := deadline - time.monotonic()) > 0:
            time.sleep(min(left, _TICK_SECONDS))
        return self._set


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
    command may be in progress. A run left unfinished exits with 75, so that a later run
    continues it.
    """
    database = deployment.config.database
    with connect(database, deployment.secrets.database_password) as connection:
        check_schema(connection)
        state = BatchRun(connection, start_run(connection, command), StopFlag())
        with _stop_on_signals(state.stop):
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


@contextmanager
def _stop_on_signals(stop: StopFlag) -> Generator[None]:
    def handle(number: int, frame: FrameType | None) -> None:
        del frame
        if not stop.is_set():
            _logger.warning("%s: stopping after the units in progress", signal.strsignal(number))
        stop.set()

    previous = {number: signal.signal(number, handle) for number in _SIGNALS}
    try:
        yield
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def _record_failure(state: BatchRun, outcome: Outcome) -> None:
    try:
        finish_run(state.connection, state.run, outcome, state.counts)
    except ExplorerError as err:
        # The next run closes this one as interrupted, and the original error matters more.
        _logger.warning("cannot record the end of run %d: %s", state.run.id, err)
