import http.client
import json
import re
import socket
import subprocess
import sys
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import cast
from urllib.parse import urlencode

import pytest

from explorer.db.connection import connect
from explorer.testing.database import TEST_DATABASE, TEST_PASSWORD, drop_database
from explorer_api.app import SearchResponse

pytestmark = pytest.mark.db

_LAUNCHER = Path(__file__).with_name("e2e_api.py")
# The launcher builds a database and its corpus first, which takes long on a busy machine.
_START_SECONDS = 90


@dataclass(frozen=True, slots=True)
class _Launched:
    process: subprocess.Popen[bytes]
    port: int
    database: str
    log: Path


@contextmanager
def _launch(tmp_path: Path) -> Generator[_Launched]:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
    log = tmp_path / "launcher.log"
    command = [sys.executable, str(_LAUNCHER), "--port", str(port)]
    with log.open("wb") as errors:
        # The launcher of this repository with a port from the test, no input of a user.
        process = subprocess.Popen(command, stderr=errors)  # noqa: S603
    try:
        _wait_for(port, process, log)
        database = _database_in(log)
        assert database is not None
        yield _Launched(process, port, database, log)
    finally:
        process.terminate()
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        # On Windows terminate kills the launcher before it drops its database, also when
        # it never answered. The name is in the log from the moment the database exists.
        if (left := _database_in(log)) is not None:
            drop_database(left)


def _read(log: Path) -> str:
    # The launcher writes its standard error in the encoding of the system, cp1252 on Windows.
    return log.read_text(encoding="utf-8", errors="replace")


def _database_in(log: Path) -> str | None:
    found = re.search(r"in the database (\w+) of test-db", _read(log))
    return None if found is None else found.group(1)


def _get(port: int, path: str) -> tuple[int, bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        connection.request("GET", path)
        answer = connection.getresponse()
        return answer.status, answer.read()
    finally:
        connection.close()


def _wait_for(port: int, process: subprocess.Popen[bytes], log: Path) -> None:
    deadline = time.monotonic() + _START_SECONDS
    while time.monotonic() < deadline:
        if process.poll() is not None:
            pytest.fail(f"the launcher ended with {process.returncode}: {_read(log)}")
        try:
            status, body = _get(port, "/openapi.json")
        except OSError:
            time.sleep(0.2)
            continue
        # Another program could have taken the free port before the launcher listens on it.
        assert status == 200
        document = cast("dict[str, dict[str, object]]", json.loads(body))
        assert document["info"]["title"] == "Theses explorer"
        return
    pytest.fail(f"the launcher did not answer in {_START_SECONDS} s: {_read(log)}")


def _database_exists(name: str) -> bool:
    with connect(TEST_DATABASE, TEST_PASSWORD) as connection:
        found = connection.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,))
        return found.fetchone() is not None


def test_launcher_answers_a_search_over_the_synthetic_corpus(tmp_path: Path) -> None:
    with _launch(tmp_path) as launched:
        query = urlencode({"q": "sluneční energie v bateriích"})
        status, body = _get(launched.port, f"/v1/search?{query}")
    assert status == 200
    best = SearchResponse.model_validate_json(body).theses[0]
    assert best.thesis_id == "fake-0001"
    assert best.dspace_url == "https://dspace.fake.test/handle/fake-0001"


@pytest.mark.linux
def test_launcher_drops_its_database_after_sigterm(tmp_path: Path) -> None:
    with _launch(tmp_path) as launched:
        assert _database_exists(launched.database)
        launched.process.terminate()
        assert launched.process.wait(timeout=60) == 0, _read(launched.log)
        assert not _database_exists(launched.database)
