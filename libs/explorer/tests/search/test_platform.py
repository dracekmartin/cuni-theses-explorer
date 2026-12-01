from pathlib import Path

import pytest

from explorer.domain import AccessStatus, InvalidRequest, Language
from explorer.models.embedding import EncoderCache
from explorer.registrations import builtin_registry
from explorer.search.platform import PlatformWrapper
from explorer.search.searcher import PLATFORM_STAGES
from explorer.search.setups import load_setup
from explorer.testing.fake_access import FakeAccess
from explorer.testing.fake_index import (
    SAMPLE_CHUNKS,
    FakeChunk,
    FakeCurrentBuilds,
    FakeDenseIndex,
    sample_index,
)

_SETUP = Path(__file__).parents[4] / "config" / "setups" / "bge-m3-dense.toml"
_QUERY = "sluneční energie v bateriích"
_REGISTRY = builtin_registry()


def _platform(index: FakeDenseIndex, access: FakeAccess) -> PlatformWrapper:
    builds = FakeCurrentBuilds({}, every_name=index)
    setup = load_setup(_SETUP, _REGISTRY, builds, EncoderCache(_REGISTRY, "cpu"))
    return PlatformWrapper(setup, access)


@pytest.fixture
def access() -> FakeAccess:
    return FakeAccess(*{chunk.thesis_id for chunk in SAMPLE_CHUNKS})


@pytest.fixture
def platform(access: FakeAccess) -> PlatformWrapper:
    access.set("fake-0005", version=2)
    return _platform(sample_index(), access)


def _found(platform: PlatformWrapper, text: str = _QUERY) -> list[str]:
    return [t.thesis_id for t in platform.search(text, None, 10).theses.candidates]


def test_search_finds_the_thesis_that_shares_the_words(platform: PlatformWrapper) -> None:
    assert _found(platform)[0] == "fake-0001"


def test_trace_names_the_platform_and_every_step(platform: PlatformWrapper) -> None:
    result = platform.search(_QUERY, Language.CS, 3)
    stages = [entry.stage for entry in result.trace]
    assert stages == ["analysis", "chunks", "theses", "visibility"]
    # SetupFile refuses only the names in PLATFORM_STAGES, so the platform adds no other.
    assert {stage for stage in stages if stage not in {"chunks", "theses"}} == PLATFORM_STAGES
    assert result.trace[-1].ranking == result.theses


def test_withdrawn_thesis_is_not_found(platform: PlatformWrapper, access: FakeAccess) -> None:
    access.set("fake-0001", status=AccessStatus.WITHDRAWN)
    assert "fake-0001" not in _found(platform)


def test_corrected_thesis_is_hidden_until_its_new_version_is_indexed(
    platform: PlatformWrapper, access: FakeAccess
) -> None:
    access.set("fake-0001", version=2)
    assert "fake-0001" not in _found(platform)
    # The index holds version 2 of fake-0005, as the catalog does.
    assert "fake-0005" in _found(platform, "Dějiny pivovarnictví v jižních Čechách")


def test_locked_text_hides_the_thesis_found_by_its_body(
    platform: PlatformWrapper, access: FakeAccess
) -> None:
    access.set("fake-0001", status=AccessStatus.TEXT_LOCKED)
    assert "fake-0001" not in _found(platform)


def test_thesis_the_catalog_does_not_know_is_not_found(
    platform: PlatformWrapper, access: FakeAccess
) -> None:
    access.forget("fake-0001")
    assert "fake-0001" not in _found(platform)


def test_hidden_theses_leave_room_for_the_next_ones() -> None:
    chunks = [FakeChunk(i, f"fake-000{i}", "pivo a chmel") for i in range(1, 6)]
    access = FakeAccess(*(chunk.thesis_id for chunk in chunks))
    access.set("fake-0001", status=AccessStatus.WITHDRAWN)
    access.set("fake-0002", status=AccessStatus.WITHDRAWN)
    platform = _platform(FakeDenseIndex(chunks), access)
    found = platform.search("pivo a chmel", None, 3).theses.candidates
    assert [t.thesis_id for t in found] == ["fake-0003", "fake-0004", "fake-0005"]


@pytest.mark.parametrize("limit", [0, 101])
def test_limit_outside_the_range_is_refused(platform: PlatformWrapper, limit: int) -> None:
    with pytest.raises(InvalidRequest, match="between 1 and 100"):
        platform.search(_QUERY, None, limit)


def test_empty_query_is_refused(platform: PlatformWrapper) -> None:
    with pytest.raises(InvalidRequest, match="empty"):
        platform.search("  ", None, 10)
