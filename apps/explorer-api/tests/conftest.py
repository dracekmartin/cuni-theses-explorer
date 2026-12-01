"""The application with the fake models, which only the tests of explorer-api build.

The command `explorer-api serve` refuses a setup with a fake model when it starts.
"""

import logging
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from explorer.harvest.dspace import DspaceConfig
from explorer.models.embedding import EncoderCache
from explorer.registrations import builtin_registry
from explorer.search.platform import PlatformWrapper
from explorer.search.setups import load_setup
from explorer.search.visibility import AccessLookup
from explorer.testing.fake_access import FakeAccess
from explorer.testing.fake_cards import FakeCards
from explorer.testing.fake_index import (
    SAMPLE_CHUNKS,
    FakeChunk,
    FakeCurrentBuilds,
    FakeDenseIndex,
)
from explorer_api.app import create_app
from explorer_api.logs import QUERIES

_SETUP = Path(__file__).parents[3] / "config" / "setups" / "bge-m3-dense.toml"

type ClientFactory = Callable[[PlatformWrapper], TestClient]
type PlatformFactory = Callable[[Sequence[FakeChunk], AccessLookup], PlatformWrapper]


@pytest.fixture
def access() -> FakeAccess:
    found = FakeAccess(*{chunk.thesis_id for chunk in SAMPLE_CHUNKS})
    found.set("fake-0005", version=2)
    return found


@pytest.fixture
def cards() -> FakeCards:
    return FakeCards(*{chunk.thesis_id for chunk in SAMPLE_CHUNKS})


@pytest.fixture
def dspace() -> DspaceConfig:
    return DspaceConfig(url="https://dspace.fake.test")


@pytest.fixture
def platform_over() -> PlatformFactory:
    def build(chunks: Sequence[FakeChunk], access: AccessLookup) -> PlatformWrapper:
        registry = builtin_registry()
        builds = FakeCurrentBuilds({}, every_name=FakeDenseIndex(chunks))
        setup = load_setup(_SETUP, registry, builds, EncoderCache(registry, "cpu"))
        return PlatformWrapper(setup, access)

    return build


@pytest.fixture
def platform(platform_over: PlatformFactory, access: FakeAccess) -> PlatformWrapper:
    return platform_over(SAMPLE_CHUNKS, access)


@pytest.fixture
def client_with(cards: FakeCards, dspace: DspaceConfig) -> Iterator[ClientFactory]:
    clients: list[TestClient] = []

    def build(platform: PlatformWrapper) -> TestClient:
        app = create_app(lambda: platform, cards, dspace)
        # A 500 comes back as an answer, as a client sees it, not as an exception.
        client = TestClient(app, raise_server_exceptions=False)
        clients.append(client)
        return client

    yield build
    for client in clients:
        client.close()


@pytest.fixture
def client(client_with: ClientFactory, platform: PlatformWrapper) -> TestClient:
    return client_with(platform)


@pytest.fixture
def clean_logging() -> Iterator[None]:
    """Restore the handlers and levels that `configure_logging` replaces."""
    root = logging.getLogger()
    saved = (root.handlers[:], root.level, QUERIES.handlers[:], QUERIES.level)
    yield
    root.handlers[:], QUERIES.handlers[:] = saved[0], saved[2]
    root.setLevel(saved[1])
    QUERIES.setLevel(saved[3])
