import pytest

from explorer.config import validate
from explorer.domain import ConfigurationError
from explorer.registrations import builtin_registry
from explorer.search.analysis import QueryAnalyzer
from explorer.search.pipeline import PipelineSearcher, SetupFile
from explorer.search.searcher import PLATFORM_STAGES
from explorer.testing import fake_encoder
from explorer.testing.fake_index import FAKE_ENCODER, FakeCurrentBuilds, sample_index
from explorer.texts.languages import SimplemmaDetector

_REGISTRY = builtin_registry()
_SOURCE = {"type": "source.dense.v1", "index": "chunks.fake"}
_BEST = {"type": "aggregate.best.v1", "input": "chunks"}
_LANGUAGE = {"type": "language.simplemma.v1"}


def _setup(steps: object, output: str = "theses") -> SetupFile:
    content = {"name": "test", "output": output, "steps": steps, "query_language": _LANGUAGE}
    return validate(SetupFile, content, "test")


def _searcher(steps: dict[str, object], output: str = "theses") -> PipelineSearcher:
    setup = _setup(steps, output)
    builds = FakeCurrentBuilds({"chunks.fake": sample_index()})
    return PipelineSearcher(setup, _REGISTRY, builds)


def _refused(steps: dict[str, object], match: str, output: str = "theses") -> None:
    with pytest.raises(ConfigurationError, match=match):
        _searcher(steps, output)


def test_settings_fill_in_the_defaults() -> None:
    settings = _searcher({"chunks": _SOURCE, "theses": _BEST}).settings
    assert settings == {
        "output": "theses",
        "steps": {
            "chunks": {
                "type": "source.dense.v1",
                "index": "chunks.fake",
                "depth": 200,
                "ef_search": None,
            },
            "theses": {"type": "aggregate.best.v1", "input": "chunks"},
        },
    }


def test_trace_has_every_step_after_the_steps_it_reads() -> None:
    searcher = _searcher({"theses": _BEST, "chunks": _SOURCE})
    encoder = fake_encoder.FACTORY.create(FAKE_ENCODER.params, "test")
    analyzer = QueryAnalyzer({FAKE_ENCODER.key: encoder}, SimplemmaDetector())
    query = analyzer.analyze("sluneční energie", None)
    result = searcher.search(query, 3)
    assert [entry.stage for entry in result.trace] == ["chunks", "theses"]
    assert len(result.theses.candidates) == 3
    assert result.theses.candidates[0].thesis_id == "fake-0001"


def test_unknown_type_of_a_step_is_refused() -> None:
    _refused({"chunks": {**_SOURCE, "type": "source.nothing.v1"}, "theses": _BEST}, "unknown step")


def test_step_without_a_type_is_refused() -> None:
    _refused({"chunks": {"index": "chunks.fake"}, "theses": _BEST}, "type")


def test_unknown_key_of_a_step_is_refused() -> None:
    _refused({"chunks": {**_SOURCE, "dept": 10}, "theses": _BEST}, "step 'chunks'")


def test_steps_as_an_array_are_refused() -> None:
    steps = [{**_SOURCE, "name": "chunks"}, {**_SOURCE, "name": "chunks", "depth": 1}, _BEST]
    with pytest.raises(ConfigurationError, match=r"tables \[steps\.<name>\]"):
        _setup(steps)


def test_setup_without_a_language_detector_is_refused() -> None:
    content = {"name": "test", "output": "theses", "steps": {"chunks": _SOURCE, "theses": _BEST}}
    with pytest.raises(ConfigurationError, match="query_language"):
        validate(SetupFile, content, "test")


def test_name_inside_a_step_is_refused() -> None:
    _refused({"chunks": {**_SOURCE, "name": "other"}, "theses": _BEST}, "has a key name")


@pytest.mark.parametrize("stage", sorted(PLATFORM_STAGES))
def test_step_with_the_name_of_a_stage_of_the_platform_is_refused(stage: str) -> None:
    steps: dict[str, object] = {"chunks": _SOURCE, stage: _BEST}
    _refused(steps, f"steps named like stages of the platform: '{stage}'", stage)


def test_every_step_named_like_a_stage_of_the_platform_is_listed() -> None:
    steps: dict[str, object] = {"chunks": _SOURCE, "analysis": _BEST, "visibility": _BEST}
    _refused(steps, "stages of the platform: 'analysis', 'visibility'", "analysis")


def test_output_that_is_not_a_step_is_refused() -> None:
    _refused({"chunks": _SOURCE, "theses": _BEST}, "output 'result' is not a step", "result")


def test_input_that_is_not_a_step_is_refused() -> None:
    _refused({"theses": {**_BEST, "input": "dense"}}, "reads 'dense', which is not a step")


def test_cycle_is_refused() -> None:
    _refused(
        {"theses": {**_BEST, "input": "again"}, "again": {**_BEST, "input": "theses"}},
        "reads itself",
    )


def test_step_outside_the_tree_is_refused() -> None:
    _refused({"chunks": _SOURCE, "theses": _BEST, "extra": _SOURCE}, r"\['extra'\]")


def test_output_of_chunks_is_refused() -> None:
    _refused({"chunks": _SOURCE}, "ranks chunks, not theses", "chunks")


def test_aggregation_of_theses_is_refused() -> None:
    _refused(
        {"chunks": _SOURCE, "theses": _BEST, "again": {**_BEST, "input": "theses"}},
        "step 'again': aggregate.best.v1 needs chunks",
        "again",
    )


def test_index_without_a_build_is_refused() -> None:
    _refused({"chunks": {**_SOURCE, "index": "chunks.missing"}, "theses": _BEST}, "no finished")


def test_limit_below_one_is_a_bug() -> None:
    searcher = _searcher({"chunks": _SOURCE, "theses": _BEST})
    encoder = fake_encoder.FACTORY.create(FAKE_ENCODER.params, "test")
    query = QueryAnalyzer({FAKE_ENCODER.key: encoder}, SimplemmaDetector()).analyze("energie", None)
    with pytest.raises(ValueError, match="limit"):
        searcher.search(query, 0)
