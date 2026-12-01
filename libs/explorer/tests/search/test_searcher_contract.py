"""What the searcher of every setup in `config/setups/` promises, over fake indexes."""

import json
from pathlib import Path

import pytest

from explorer.models.embedding import EncoderCache
from explorer.registrations import builtin_registry
from explorer.search.analysis import QueryAnalyzer
from explorer.search.setups import LoadedSetup, load_setup
from explorer.testing.fake_index import FakeCurrentBuilds, sample_index

_SETUPS = sorted((Path(__file__).parents[4] / "config" / "setups").glob("*.toml"))
_REGISTRY = builtin_registry()


def _load(path: Path, builds: FakeCurrentBuilds) -> LoadedSetup:
    return load_setup(path, _REGISTRY, builds, EncoderCache(_REGISTRY, "cpu"))


@pytest.fixture(params=_SETUPS, ids=[path.stem for path in _SETUPS])
def setup(request: pytest.FixtureRequest) -> LoadedSetup:
    path: Path = request.param
    return _load(path, FakeCurrentBuilds({}, every_name=sample_index()))


def _search(setup: LoadedSetup, text: str, limit: int = 10) -> list[tuple[str, float]]:
    query = QueryAnalyzer(setup.encoders, setup.language_detector).analyze(text, None)
    result = setup.searcher.search(query, limit)
    return [(t.thesis_id, t.score) for t in result.theses.candidates]


def test_there_is_a_setup() -> None:
    assert _SETUPS


@pytest.mark.parametrize("limit", [1, 2, 100])
def test_searcher_returns_at_most_the_limit(setup: LoadedSetup, limit: int) -> None:
    assert 0 < len(_search(setup, "sluneční energie", limit)) <= limit


def test_searcher_ranks_by_score_and_breaks_ties_by_id(setup: LoadedSetup) -> None:
    found = _search(setup, "Dějiny pivovarnictví v jižních Čechách")
    assert found == sorted(found, key=lambda pair: (-pair[1], pair[0]))
    assert len({thesis for thesis, _ in found}) == len(found)


def test_same_query_gives_the_same_ranking(setup: LoadedSetup) -> None:
    assert _search(setup, "strategická videohra") == _search(setup, "strategická videohra")


def test_settings_are_plain_json(setup: LoadedSetup) -> None:
    settings = setup.searcher.settings
    assert json.loads(json.dumps(settings)) == settings


def test_searcher_asks_for_its_builds_only_when_it_loads(setup: LoadedSetup) -> None:
    builds = FakeCurrentBuilds({}, every_name=sample_index())
    loaded = _load(next(p for p in _SETUPS if p.stem == setup.name), builds)
    assert builds.asked == set(loaded.searcher.indexes)
    builds.asked.clear()
    _search(loaded, "sluneční energie")
    assert builds.asked == set()
