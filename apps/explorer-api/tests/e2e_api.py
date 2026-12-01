"""The API over the synthetic corpus in test-db, for the browser tests of the web UI.

They are to start it with `uv run --no-sync python apps/explorer-api/tests/e2e_api.py
--port <port>` from the root of the repository. It creates a database of its own in the
service test-db of Compose, fills it with the theses of `SyntheticCorpus` and serves the
setup `corpus`, whose index embeds with the fake encoder. It drops the database when it
stops on Ctrl+C or SIGTERM. A kill, as on Windows, leaves the database in test-db. The CI
job `web` installs explorer-api without the groups `dev` and `experiments`, so the script
uses neither pytest nor hypothesis.
"""

import argparse
import logging
import signal
import tempfile
from pathlib import Path

import uvicorn

from explorer.deployment import Deployment, DeploymentConfig, LoggingConfig, Secrets
from explorer.harvest.dspace import DspaceConfig
from explorer.registrations import builtin_registry
from explorer.testing.corpus import SyntheticCorpus
from explorer.testing.corpus_setup import write_corpus_setup
from explorer.testing.database import TEST_PASSWORD, create_template, drop_database, unique_name
from explorer_api.logs import configure_logging
from explorer_api.start import open_app

DEFAULT_PORT = 8090
# The links of the theses lead here, and the browser tests never open them.
_DSPACE = DspaceConfig(url="https://dspace.fake.test")
_LOG = logging.getLogger("e2e_api")


def main() -> None:
    """Serve the synthetic corpus until Ctrl+C or SIGTERM, then drop its database."""
    parser = argparse.ArgumentParser(description="The API over the synthetic corpus.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="The port to listen on.")
    port: int = parser.parse_args().port
    # uvicorn stops on SIGTERM and then sends it again, which would end the process before
    # the database is dropped. Ctrl+C instead ends `uvicorn.run`, so SIGTERM acts as Ctrl+C.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    configure_logging(LoggingConfig())
    database = create_template(unique_name("e2e"))
    try:
        # The tests of the launcher read the name, so that they can drop a database that
        # a killed launcher leaves.
        _LOG.info("the synthetic corpus is in the database %s of test-db", database.name)
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            SyntheticCorpus(database, folder / "files").update()
            config = DeploymentConfig(
                database=database, default_setup=write_corpus_setup(folder), dspace=_DSPACE
            )
            deployment = Deployment(config, Secrets(database_password=TEST_PASSWORD))
            with open_app(deployment, builtin_registry(), allow_fake_parts=True) as app:
                uvicorn.run(app, host="127.0.0.1", port=port, log_config=None, access_log=False)
    finally:
        drop_database(database.name)
        _LOG.info("dropped the database %s", database.name)


if __name__ == "__main__":
    main()
