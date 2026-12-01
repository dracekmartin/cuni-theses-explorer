"""`open_app`, the application of `explorer-api serve` over the database of a deployment.

Before it gives the application, it checks the schema of the database, loads the default
setup and refuses a setup that uses a fake part. The test of `serve` opens it over the
synthetic corpus and allows the fake encoder of that corpus.
"""

import logging
from collections.abc import Generator
from contextlib import contextmanager

from fastapi import FastAPI

from explorer.catalog.cards import build_card_lookup
from explorer.db.connection import borrow_connection, open_pool
from explorer.db.migrations import check_schema
from explorer.deployment import Deployment
from explorer.domain import ConfigurationError
from explorer.indexes.current import CurrentBuilds
from explorer.models.embedding import EncoderCache
from explorer.registry import Registry
from explorer.search.platform import PlatformWrapper
from explorer.search.setups import load_setup
from explorer.search.visibility import build_access_lookup
from explorer_api.app import create_app

_LOG = logging.getLogger(__name__)


@contextmanager
def open_app(
    deployment: Deployment, registry: Registry, *, allow_fake_parts: bool = False
) -> Generator[FastAPI]:
    """Yield the application that searches with the default setup of `deployment`.

    The application reads the database through a pool of connections, which closes when the
    block ends. Before it yields, it checks that the database has exactly the migrations of
    this program and loads the setup: the setup file, the current build of each index spec,
    and the reference outputs that the encoder of each index has to give. The link of each
    thesis leads to its page in the DSpace of the deployment.

    Raises:
        ConfigurationError: The deployment names no default setup, the database refuses the
            login or has other migrations, the setup does not load (for example because an
            index spec has no finished build), or the setup uses a part that the registry
            marks as fake and `allow_fake_parts` is false.
        Unavailable: The database does not answer, or the model of an encoder cannot load.
    """
    # Before the database, so that a deployment without a setup ends with 78 even while the
    # database does not answer, and no script starts it again and again.
    path = deployment.require_default_setup()
    database = deployment.config.database
    with open_pool(database, deployment.secrets.database_password) as pool:
        with borrow_connection(pool, "cannot check the schema of the database") as connection:
            check_schema(connection)
        builds = CurrentBuilds(pool, registry)
        encoders = EncoderCache(registry, deployment.config.models.device)
        setup = load_setup(path, registry, builds, encoders)
        if setup.fake_parts and not allow_fake_parts:
            names = ", ".join(sorted(setup.fake_parts))
            raise ConfigurationError(
                f"the setup {setup.name} uses fake parts, which the API does not serve: {names}"
            )
        platform = PlatformWrapper(setup, build_access_lookup(pool))
        _LOG.info("the API serves the setup %s with fingerprint %s", setup.name, setup.fingerprint)
        yield create_app(lambda: platform, build_card_lookup(pool), deployment.config.dspace)
