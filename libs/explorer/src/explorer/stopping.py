"""How a command ends before its work is done, and what its exit code tells the caller.

SIGTERM and Ctrl+C set the stop flag of a command that works in units of work. The command
looks at the flag between its units. Once it is set, the command finishes the unit in
progress, saves it and exits with `EXIT_LATER`, so a later run continues with the next
unit. A command exits with `EXIT_LATER` also when a service does not answer, and with
`EXIT_CONFIGURATION` when no later run can succeed before the configuration changes.
"""

import logging
import signal
import time
from collections.abc import Generator
from contextlib import contextmanager
from types import FrameType

# From sysexits: a later run can succeed.
EXIT_LATER = 75
# From sysexits: the configuration has to change before a run can succeed.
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
        return self._set

    def wait(self, seconds: float) -> bool:
        """Wait the given seconds, shorter when the flag is set, and return the flag."""
        deadline = time.monotonic() + seconds
        while not self._set and (left := deadline - time.monotonic()) > 0:
            time.sleep(min(left, _TICK_SECONDS))
        return self._set


@contextmanager
def stop_on_signals(stop: StopFlag) -> Generator[None]:
    """Set `stop` on SIGTERM and Ctrl+C inside the block, instead of ending the process.

    After the block the handlers from before it hold again.
    """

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
