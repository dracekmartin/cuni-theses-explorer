from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from hypothesis import given
from hypothesis import strategies as st

from explorer.config import ConfigModel
from explorer.domain import ConfigurationError, Language
from explorer.indexes.builds import IndexBuild
from explorer.models.embedding import EMBEDDING, EncoderCache
from explorer.models.reference import ReferenceOutputs, compute_reference_outputs
from explorer.registrations import builtin_registry
from explorer.registry import Factory, Registry
from explorer.search import aggregate, dense
from explorer.search.analysis import QueryAnalyzer
from explorer.search.setups import LoadedSetup, compute_fingerprint, load_setup
from explorer.search.steps import STEP
from explorer.testing import fake_encoder
from explorer.testing.fake_index import (
    FAKE_ENCODER,
    SAMPLE_CHUNKS,
    FakeChunk,
    FakeCurrentBuilds,
    FakeDenseIndex,
    sample_index,
)
from explorer.texts import languages
from explorer.texts.languages import LANGUAGE

_REGISTRY = builtin_registry()
_SETUP = """
name = "{name}"
output = "theses"

[steps.chunks]
type = "source.dense.v1"
index = "chunks.fake"
depth = {depth}
{step_keys}

[steps.theses]
type = "aggregate.best.v1"
input = "chunks"

[query_language]
type = "{detector}"
{detector_keys}
"""


def _write(
    folder: Path,
    name: str,
    depth: int = 200,
    step_keys: str = "",
    file_name: str | None = None,
    detector: str = "language.simplemma.v1",
    detector_keys: str = "",
) -> Path:
    path = folder / f"{file_name or name}.toml"
    content = _SETUP.format(
        name=name,
        depth=depth,
        step_keys=step_keys,
        detector=detector,
        detector_keys=detector_keys,
    )
    path.write_text(content, encoding="utf-8")
    return path


def _load(
    path: Path,
    builds: FakeCurrentBuilds | None = None,
    encoders: EncoderCache | None = None,
    registry: Registry = _REGISTRY,
) -> LoadedSetup:
    return load_setup(
        path,
        registry,
        builds or FakeCurrentBuilds({"chunks.fake": sample_index()}),
        encoders or EncoderCache(registry, "cpu"),
    )


class _NoParams(ConfigModel):
    pass


class _AlwaysEnglish:
    def detect(self, text: str, languages: Sequence[Language]) -> tuple[Language | None, float]:
        return (Language.EN, 1.0) if text and Language.EN in languages else (None, 0.0)


def test_unknown_language_detector_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match=r"test\.toml: unknown language 'language\.x\.v1'"):
        _load(_write(tmp_path, "test", detector="language.x.v1"))


def test_unknown_key_of_the_language_detector_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match=r"test\.toml: .*query_language"):
        _load(_write(tmp_path, "test", detector_keys="threshold = 0.6"))


def test_setups_that_differ_only_in_the_detector_differ_in_fingerprint(tmp_path: Path) -> None:
    registry = builtin_registry()
    english = Factory(
        params_model=_NoParams, build=lambda _params: _AlwaysEnglish(), contract_params=_NoParams()
    )
    registry.add(LANGUAGE, "language.fake-english.v1", english)
    simplemma = _load(_write(tmp_path, "simplemma"), registry=registry)
    other = _load(_write(tmp_path, "other", detector="language.fake-english.v1"), registry=registry)
    assert simplemma.fingerprint != other.fingerprint
    analyzed = QueryAnalyzer(other.encoders, other.language_detector).analyze("energie", None)
    assert analyzed.language is Language.EN


def test_fake_encoder_of_an_index_is_a_fake_part(tmp_path: Path) -> None:
    assert _load(_write(tmp_path, "test")).fake_parts == {FAKE_ENCODER.name}


def test_setup_of_parts_that_are_not_fake_has_no_fake_parts(tmp_path: Path) -> None:
    # The fake encoder registered as a real model, as an adapter of a model would be.
    registry = Registry()
    registry.add(EMBEDDING, FAKE_ENCODER.name, replace(fake_encoder.FACTORY, fake=False))
    registry.add(STEP, "source.dense.v1", dense.FACTORY)
    registry.add(STEP, "aggregate.best.v1", aggregate.FACTORY)
    registry.add(LANGUAGE, "language.simplemma.v1", languages.FACTORY)
    assert _load(_write(tmp_path, "test"), registry=registry).fake_parts == frozenset()


def test_fake_step_and_fake_detector_are_fake_parts(tmp_path: Path) -> None:
    registry = builtin_registry()
    english = Factory(
        params_model=_NoParams,
        build=lambda _params: _AlwaysEnglish(),
        contract_params=_NoParams(),
        fake=True,
    )
    registry.add(LANGUAGE, "language.fake-english.v1", english)
    registry.add(STEP, "aggregate.fake-best.v1", replace(aggregate.FACTORY, fake=True))
    path = _write(tmp_path, "test", detector="language.fake-english.v1")
    path.write_text(
        path.read_text(encoding="utf-8").replace("aggregate.best.v1", "aggregate.fake-best.v1"),
        encoding="utf-8",
    )
    assert _load(path, registry=registry).fake_parts == {
        FAKE_ENCODER.name,
        "language.fake-english.v1",
        "aggregate.fake-best.v1",
    }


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


def _other_dimension() -> ReferenceOutputs:
    return compute_reference_outputs(fake_encoder.FACTORY.create({"dimension": 32}, "test"))


def _other_vectors() -> ReferenceOutputs:
    encoder = fake_encoder.FACTORY.create(FAKE_ENCODER.params, "test")
    outputs = compute_reference_outputs(encoder).outputs
    vectors = [output.vector for output in outputs]
    shifted = vectors[1:] + vectors[:1]
    return ReferenceOutputs(
        outputs=tuple(
            output.model_copy(update={"vector": vector})
            for output, vector in zip(outputs, shifted, strict=True)
        )
    )


@pytest.mark.parametrize(
    "reference", [_other_dimension, _other_vectors], ids=["dimension", "vectors"]
)
def test_encoder_that_does_not_give_the_reference_outputs_of_the_build_is_refused(
    tmp_path: Path, reference: Callable[[], ReferenceOutputs]
) -> None:
    # As after an upgrade of the library of a model, which changes the vectors it gives.
    index = FakeDenseIndex(SAMPLE_CHUNKS, reference_outputs=reference())
    with pytest.raises(ConfigurationError, match=r"test\.toml: the encoder of index chunks\.fake"):
        _load(_write(tmp_path, "test"), FakeCurrentBuilds({"chunks.fake": index}))


def test_error_in_a_step_names_the_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match=r"test\.toml: the index 'chunks.fake' has no"):
        _load(_write(tmp_path, "test"), FakeCurrentBuilds({}))


def test_fingerprint_changes_with_the_settings_and_the_revision(tmp_path: Path) -> None:
    base = _load(_write(tmp_path, "base")).fingerprint
    deeper = _load(_write(tmp_path, "deeper", depth=100)).fingerprint
    longer = _load(_write(tmp_path, "longer", step_keys="ef_search = 400")).fingerprint
    later = FakeDenseIndex(SAMPLE_CHUNKS, IndexBuild(build_id=1, revision=2))
    updated = _load(_write(tmp_path, "updated"), FakeCurrentBuilds({"chunks.fake": later}))
    assert len({base, deeper, longer, updated.fingerprint}) == 4


def test_candidate_list_longer_than_pgvector_allows_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match=r"(?s)test\.toml: step 'chunks'.*ef_search"):
        _load(_write(tmp_path, "test", step_keys="ef_search = 1001"))


def test_setup_reads_the_build_it_loaded_with_until_it_loads_again(tmp_path: Path) -> None:
    builds = FakeCurrentBuilds({"chunks.fake": sample_index()})
    path = _write(tmp_path, "test")
    loaded = _load(path, builds)
    newer = IndexBuild(build_id=2, revision=1)
    builds.publish("chunks.fake", FakeDenseIndex([FakeChunk(99, "fake-0099", "energie")], newer))
    query = QueryAnalyzer(loaded.encoders, loaded.language_detector).analyze(
        "sluneční energie", None
    )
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
    st.dictionaries(st.text(max_size=4), st.integers(min_value=1), max_size=3),
)
def test_fingerprint_does_not_depend_on_the_order_of_keys(
    settings: dict[str, object], revisions: dict[str, int]
) -> None:
    builds = {
        name: IndexBuild(build_id=number, revision=revision)
        for number, (name, revision) in enumerate(revisions.items(), start=1)
    }
    turned = {name: builds[name] for name in reversed(list(builds))}
    flipped = cast("dict[str, object]", _reversed(settings))
    assert compute_fingerprint(settings, builds) == compute_fingerprint(flipped, turned)
