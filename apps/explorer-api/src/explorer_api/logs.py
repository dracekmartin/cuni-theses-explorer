"""The logs of the API: the general log with the id of each request, and the log of queries.

The text of a query goes only to the logger `explorer.queries`, which does not propagate its
records to the root logger and carries no id of a request. The deployment is to send the log
of queries elsewhere and delete it after a limited time, so the two logs cannot be joined.
Until then `configure_logging` writes both to standard error.
"""

import logging
import sys
from contextvars import ContextVar
from typing import override

from explorer.deployment import LoggingConfig

QUERIES = logging.getLogger("explorer.queries")
# Set at import, so no record of a query reaches the general log, configured or not.
QUERIES.propagate = False

# Set by the middleware of the API for one request. FastAPI runs sync routes and handlers in
# the worker threads of anyio, which run each call in a copy of the context, so the id
# reaches them. A thread pool of our own, such as `ThreadPoolExecutor`, has to copy it too.
REQUEST_ID: ContextVar[str | None] = ContextVar("request_id", default=None)


class RequestIdFilter(logging.Filter):
    """Adds `request_id` to every record, `-` outside a request."""

    @override
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = REQUEST_ID.get() or "-"
        return True


def configure_logging(config: LoggingConfig) -> None:
    """Replace the handlers of the root logger and of `explorer.queries` with ones to stderr.

    The general log gets the id of the request in each line. The log of queries gets the
    time only to the minute, so its lines are harder to match with the general log by time.
    """
    general = logging.StreamHandler(sys.stderr)
    general.addFilter(RequestIdFilter())
    general.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s [%(request_id)s]: %(message)s")
    )
    root = logging.getLogger()
    root.handlers[:] = [general]
    root.setLevel(config.level)
    queries = logging.StreamHandler(sys.stderr)
    queries.setFormatter(logging.Formatter("%(asctime)s query %(message)s", "%Y-%m-%d %H:%M"))
    QUERIES.handlers[:] = [queries]
    QUERIES.setLevel(logging.INFO)
