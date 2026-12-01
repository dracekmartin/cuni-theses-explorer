import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from explorer.stopping import EXIT_LATER

pytestmark = pytest.mark.linux

_QUERIES = 4


def _answered(progress: Path) -> int:
    # Complete lines only, without the header, while the run may be writing the next one.
    if not progress.exists():
        return 0
    return max(progress.read_bytes().count(b"\n") - 1, 0)


def test_sigterm_stops_the_run_after_the_query_in_progress_with_75(
    new_root: Callable[[str], Path],
) -> None:
    root = new_root("repository")
    progress = root / "data/runs/explorer-eval/v1/bge-m3-dense.progress.jsonl"
    command = [sys.executable, str(Path(__file__).with_name("fake_search_run.py")), str(root)]
    # The Python of the tests with a script of the tests, no input of a user.
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)  # noqa: S603
    try:
        deadline = time.monotonic() + 60
        while _answered(progress) == 0:
            assert process.poll() is None, process.communicate()[1].decode("utf-8", "replace")
            assert time.monotonic() < deadline
            time.sleep(0.01)
        process.send_signal(signal.SIGTERM)
        _, errors = process.communicate(timeout=30)
    finally:
        # A failed wait would otherwise leave the process running after the test.
        process.kill()
    assert process.returncode == EXIT_LATER, errors.decode("utf-8", "replace")
    # The signal comes after the first answer, so the query in progress was the second one
    # at least, and the run saved it.
    assert 2 <= _answered(progress) < _QUERIES
    assert not (root / "data/runs/explorer-eval/v1/bge-m3-dense.run").exists()
