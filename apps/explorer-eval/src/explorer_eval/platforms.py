"""The platform wrapper of a setup in `config/setups/` over the database of a deployment.

The program explorer-eval opens a setup here, and its commands search with the result. The
setup reads the current index builds from PostgreSQL, and the visibility guard reads the
access status from the catalog of the same database. The program never searches with
a build of another database.
"""

import logging
import os
import sys
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from explorer.db.connection import borrow_connection, open_pool
from explorer.db.migrations import check_schema
from explorer.deployment import LoggingConfig, load_deployment
from explorer.indexes.current import CurrentBuilds
from explorer.models.embedding import EncoderCache
from explorer.registrations import builtin_registry
from explorer.search.platform import PlatformWrapper
from explorer.search.setups import load_setup
from explorer.search.visibility import build_access_lookup
from explorer_eval.verdicts import SETUPS


@contextmanager
def open_platform(setup: str, config: Path | None) -> Generator[PlatformWrapper]:
    """Open the setup `setup` of `config/setups/` over the deployment `config` for a block.

    `config` is the option `--config`, and without it `EXPLORER_CONFIG` names the
    deployment. `config` and the setup file count from the working directory, the root of
    the repository, and the paths inside the deployment from its folder. The function also
    configures the logging of the process at the level of the deployment, as the start of
    the program. The models compute on the device of the deployment. The block keeps a pool
    of connections, which closes after it.

    Raises:
        ConfigurationError: The deployment, its database or the setup is wrong, or the
            database lacks a migration of this program.
        Unavailable: The database does not answer.
    """
    deployment = load_deployment(config, os.environ)
    _configure_logging(deployment.config.logging)
    registry = builtin_registry()
    database = deployment.config.database
    with open_pool(database, deployment.secrets.database_password) as pool:
        with borrow_connection(pool, "cannot check the schema") as connection:
            check_schema(connection)
        builds = CurrentBuilds(pool, registry)
        encoders = EncoderCache(registry, deployment.config.models.device)
        loaded = load_setup(SETUPS / f"{setup}.toml", registry, builds, encoders)
        yield PlatformWrapper(loaded, build_access_lookup(pool))


def _configure_logging(config: LoggingConfig) -> None:
    logging.basicConfig(
        level=config.level,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
