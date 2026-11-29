"""The record of the runs of batch commands in the catalog.

A run holds an advisory lock of its command on its connection until it ends. PostgreSQL
drops the lock when the session ends. A run without an end whose lock is free therefore
belongs to a process that died, and the next run of the command closes it as interrupted.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb

from explorer.db.connection import passing_failures
from explorer.domain import Unavailable

_logger = logging.getLogger(__name__)
# The first of the two keys of the lock, the second is a hash of the name of the command.
_LOCKS = 4_242_002


class Outcome(StrEnum):
    """How a run of a batch command ended."""

    DONE = "done"
    # Stopped by SIGTERM or Ctrl+C after the units in progress, a new run continues.
    STOPPED = "stopped"
    FAILED = "failed"
    # Closed by the next run, because its process ended without recording an end.
    INTERRUPTED = "interrupted"


@dataclass(frozen=True, slots=True)
class Run:
    """A started run of a batch command."""

    id: int
    command: str


def start_run(connection: Connection[TupleRow], command: str) -> Run:
    """Record the start of a run, or raise Unavailable while another run of the command lasts.

    The connection keeps the lock of the command until `finish_run` or until it closes.
    """
    with passing_failures(connection, "cannot record the start of a run"):
        locked = connection.execute(
            "SELECT pg_try_advisory_lock(%s, hashtext(%s))", (_LOCKS, command)
        ).fetchone()
        if locked is None or not locked[0]:
            raise Unavailable(f"another run of {command} is in progress")
        with connection.transaction():
            closed = connection.execute(
                "UPDATE catalog.runs SET ended_at = now(), outcome = %s"
                " WHERE command = %s AND ended_at IS NULL RETURNING id",
                (Outcome.INTERRUPTED, command),
            ).fetchall()
            row = connection.execute(
                "INSERT INTO catalog.runs (command) VALUES (%s) RETURNING id", (command,)
            ).fetchone()
    if row is None:
        raise AssertionError("INSERT ... RETURNING returned no row")
    for (run_id,) in closed:
        _logger.warning(
            "run %d of %s ended without a record, closed as interrupted", run_id, command
        )
    return Run(row[0], command)


def finish_run(
    connection: Connection[TupleRow], run: Run, outcome: Outcome, counts: Mapping[str, int]
) -> None:
    """Record the end of a run with its outcome and counts, and release the lock of its command."""
    with passing_failures(connection, "cannot record the end of a run"):
        connection.execute(
            "UPDATE catalog.runs SET ended_at = now(), outcome = %s, counts = %s WHERE id = %s",
            (outcome, Jsonb(dict(counts)), run.id),
        )
        connection.execute("SELECT pg_advisory_unlock(%s, hashtext(%s))", (_LOCKS, run.command))
