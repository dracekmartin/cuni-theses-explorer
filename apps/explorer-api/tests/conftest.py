"""The application with the fake models, which only the tests of explorer-api build.

The installed program will refuse a setup with a fake model when it starts.
"""

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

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
def dspace_address() -> str:
    return "https://dspace.fake.test"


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
def client_with(cards: FakeCards, dspace_address: str) -> Iterator[ClientFactory]:
    clients: list[TestClient] = []

    def build(platform: PlatformWrapper) -> TestClient:
        app = create_app(lambda: platform, cards, dspace_address)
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
