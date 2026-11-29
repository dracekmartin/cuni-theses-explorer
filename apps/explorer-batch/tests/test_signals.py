import os
import signal
import subprocess
import sysconfig
import threading
from pathlib import Path

import httpx2
import pytest

from explorer.db.connection import DatabaseConfig, connect
from explorer.testing.database import TEST_PASSWORD
from explorer.testing.fake_dspace import FakeDspace, fake_thesis, serve
from explorer_batch.cli import EXIT_LATER

pytestmark = [pytest.mark.db, pytest.mark.linux]

_PAGES = 20


def _config(tmp_path: Path, database: DatabaseConfig, url: str) -> Path:
    path = tmp_path / "deployment.toml"
    path.write_text(
        "[database]\n"
        f'host = "{database.host}"\nport = {database.port}\n'
        f'name = "{database.name}"\nuser = "{database.user}"\n'
        f'[dspace]\nurl = "{url}"\nrequests_per_second = 100\n',
        encoding="utf-8",
    )
    return path


def test_sigterm_stops_sync_after_the_page_in_progress_with_75(
    tmp_path: Path, database: DatabaseConfig
) -> None:
    fake = FakeDspace([fake_thesis(number) for number in range(1, _PAGES + 1)], page_size=1)
    reading = threading.Event()

    def note(request: httpx2.Request) -> None:
        if request.url.params.get("verb") == "ListRecords":
            reading.set()

    fake.on_request = note
    environment = {
        name: value for name, value in os.environ.items() if not name.startswith("EXPLORER_")
    }
    environment["EXPLORER_DATABASE_PASSWORD"] = TEST_PASSWORD.get_secret_value()
    program = Path(sysconfig.get_path("scripts")) / "explorer-batch"
    with serve(fake, delay=0.2) as url:
        command = [str(program), "--config", str(_config(tmp_path, database, url)), "sync"]
        # The program of this workspace with a path from the tests, no input of a user.
        process = subprocess.Popen(  # noqa: S603
            command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        assert reading.wait(timeout=30)
        process.send_signal(signal.SIGTERM)
        _, errors = process.communicate(timeout=30)
    assert process.returncode == EXIT_LATER, errors.decode("utf-8", "replace")
    with connect(database, TEST_PASSWORD) as connection:
        runs = connection.execute("SELECT outcome FROM catalog.runs").fetchall()
        theses = connection.execute("SELECT count(*) FROM catalog.theses").fetchone()
    pages = sum(request.url.params.get("verb") == "ListRecords" for request in fake.requests)
    assert runs == [("stopped",)]
    assert theses is not None
    assert 0 < theses[0] < _PAGES
    # One thesis on each page, so the page in progress at the signal was saved as well.
    assert theses[0] == pages
