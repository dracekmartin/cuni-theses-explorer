import json
import os
import signal
import subprocess
import sysconfig
import time
from pathlib import Path

import pytest

from explorer.stopping import EXIT_LATER
from explorer.testing.database import TEST_PASSWORD

pytestmark = [pytest.mark.db, pytest.mark.linux]

# Enough queries that the run of the synthetic corpus takes some seconds.
_QUERIES = 3000


def _answered(progress: Path) -> int:
    # Complete lines only, without the header, while the run may be writing the next one.
    if not progress.exists():
        return 0
    return max(progress.read_bytes().count(b"\n") - 1, 0)


def test_sigterm_ends_the_program_with_75_and_keeps_only_whole_answers(
    corpus_root: Path,
) -> None:
    queries = [
        json.dumps({"id": f"q-{number:04d}", "text": f"Dějiny pivovarnictví {number}"})
        for number in range(_QUERIES)
    ]
    (corpus_root / "eval/v1/queries.jsonl").write_text("\n".join(queries) + "\n", encoding="utf-8")
    progress = corpus_root / "data/runs/explorer-eval/v1/corpus.progress.jsonl"
    environment = {
        name: value for name, value in os.environ.items() if not name.startswith("EXPLORER_")
    }
    environment["EXPLORER_DATABASE_PASSWORD"] = TEST_PASSWORD.get_secret_value()
    program = Path(sysconfig.get_path("scripts")) / "explorer-eval"
    command = [
        str(program),
        "--config",
        "deployment.toml",
        "run",
        "--setup",
        "corpus",
        "--eval-version",
        "v1",
    ]
    # The program of this workspace with a path from the tests, no input of a user.
    process = subprocess.Popen(  # noqa: S603
        command,
        cwd=corpus_root,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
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
    assert 1 <= _answered(progress) < _QUERIES
    # The query in progress was finished and saved, not cut off in the middle of its line.
    assert progress.read_bytes().endswith(b"\n")
    assert not (corpus_root / "data/runs/explorer-eval/v1/corpus.run").exists()
