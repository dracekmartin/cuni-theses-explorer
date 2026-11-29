from pathlib import Path
from typing import cast

import pytest
from hypothesis import given
from hypothesis import strategies as st

from explorer.domain import ConfigurationError
from explorer.models.embedding import EncoderCache
from explorer.registrations import builtin_registry
from explorer.search.analysis import QueryAnalyzer
from explorer.search.builds import IndexBuild
from explorer.search.setups import LoadedSetup, compute_fingerprint, load_setup
from explorer.testing.fake_index import (
    FAKE_ENCODER,
    SAMPLE_CHUNKS,
    FakeChunk,
    FakeCurrentBuilds,
    FakeDenseIndex,
    sample_index,
)

_REGISTRY = builtin_registry()
_SETUP = """
name = "{name}"
output = "theses"

[steps.chunks]
type = "source.dense.v1"
index = "chunks.fake"
depth = {depth}

[steps.theses]
type = "aggregate.best.v1"
input = "chunks"
"""


def _write(folder: Path, name: str, depth: int = 200, file_name: str | None = None) -> Path:
    path = folder / f"{file_name or name}.toml"
    path.write_text(_SETUP.format(name=name, depth=depth), encoding="utf-8")
    return path


def _load(
    path: Path,
    builds: FakeCurrentBuilds | None = None,
    encoders: EncoderCache | None = None,
) -> LoadedSetup:
    return load_setup(
        path,
        _REGISTRY,
        builds or FakeCurrentBuilds({"chunks.fake": sample_index()}),
        encoders or EncoderCache(_REGISTRY, "cpu"),
    )


def test_setup_gets_the_encoder_of_its_index(tmp_path: Path) -> None:
    loaded = _load(_write(tmp_path, "test"))
    assert loaded.name == "test"
    assert list(loaded.encoders) == [FAKE_ENCODER.key]
    assert len(loaded.fingerprint) == 16


def test_setups_that_share_an_encoder_build_it_once(tmp_path: Path) -> None:
    encoders = EncoderCache(_REGISTRY, "cpu")
    first = _load(_write(tmp_path, "first"), encoders=encoders)
    second = _load(_write(tmp_path, "second", depth=50), encoders=encoders)
    assert first.encoders[FAKE_ENCODER.key] is second.encoders[FAKE_ENCODER.key]


def test_name_that_differs_from_the_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="differs from the file name"):
        _load(_write(tmp_path, "test", file_name="other"))


def test_error_in_a_step_names_the_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match=r"test\.toml: the index 'chunks.fake' has no"):
        _load(_write(tmp_path, "test"), FakeCurrentBuilds({}))


def test_fingerprint_changes_with_the_settings_and_the_snapshot(tmp_path: Path) -> None:
    base = _load(_write(tmp_path, "base")).fingerprint
    deeper = _load(_write(tmp_path, "deeper", depth=100)).fingerprint
    later = FakeDenseIndex(SAMPLE_CHUNKS, IndexBuild("fake-build-1", "fake-snapshot-2"))
    updated = _load(_write(tmp_path, "updated"), FakeCurrentBuilds({"chunks.fake": later}))
    assert len({base, deeper, updated.fingerprint}) == 3


def test_setup_reads_the_build_it_loaded_with_until_it_loads_again(tmp_path: Path) -> None:
    builds = FakeCurrentBuilds({"chunks.fake": sample_index()})
    path = _write(tmp_path, "test")
    loaded = _load(path, builds)
    newer = IndexBuild("fake-build-2", "fake-snapshot-2")
    builds.publish("chunks.fake", FakeDenseIndex([FakeChunk(99, "fake-0099", "energie")], newer))
    query = QueryAnalyzer(loaded.encoders).analyze("sluneční energie", None)
    found = loaded.searcher.search(query, 10).theses.candidates
    assert "fake-0099" not in [t.thesis_id for t in found]
    reloaded = _load(path, builds)
    found = reloaded.searcher.search(query, 10).theses.candidates
    assert [t.thesis_id for t in found] == ["fake-0099"]
    assert reloaded.fingerprint != loaded.fingerprint


def test_renamed_setup_keeps_its_fingerprint(tmp_path: Path) -> None:
    first = _load(_write(tmp_path, "first"))
    renamed = _load(_write(tmp_path, "renamed"))
    assert first.fingerprint == renamed.fingerprint


_JSON = st.recursive(
    st.none() | st.booleans() | st.integers() | st.text(max_size=4),
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=4), inner),
    max_leaves=12,
)


def _reversed(value: object) -> object:
    if isinstance(value, dict):
        items = list(cast("dict[str, object]", value).items())
        return {key: _reversed(inner) for key, inner in reversed(items)}
    if isinstance(value, list):
        return [_reversed(inner) for inner in cast("list[object]", value)]
    return value


@given(
    st.dictionaries(st.text(max_size=4), _JSON, max_size=5),
    st.dictionaries(st.text(max_size=4), st.text(max_size=4), max_size=3),
)
def test_fingerprint_does_not_depend_on_the_order_of_keys(
    settings: dict[str, object], snapshots: dict[str, str]
) -> None:
    builds = {name: IndexBuild(f"build-{name}", snapshot) for name, snapshot in snapshots.items()}
    turned = {name: builds[name] for name in reversed(list(builds))}
    flipped = cast("dict[str, object]", _reversed(settings))
    assert compute_fingerprint(settings, builds) == compute_fingerprint(flipped, turned)
