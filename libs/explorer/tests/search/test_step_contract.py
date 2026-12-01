"""What every step in the registry promises."""

from collections.abc import Sequence

import pytest

from explorer.domain import ConfigurationError
from explorer.models.embedding import EncoderSpec, Vector
from explorer.registrations import builtin_registry
from explorer.registry import Need
from explorer.search.aggregate import rank_by_best_chunk
from explorer.search.analysis import QueryAnalyzer
from explorer.search.builds import DenseIndex
from explorer.search.candidates import ChunkRanking, RankedUnit, Ranking, ThesisRanking
from explorer.search.dense import rank_nearest_chunks
from explorer.search.query import Query
from explorer.search.steps import STEP, Step
from explorer.testing import fake_encoder
from explorer.testing.fake_index import FAKE_ENCODER, SAMPLE_CHUNKS, FakeDenseIndex, sample_index
from explorer.texts.languages import SimplemmaDetector

_REGISTRY = builtin_registry()
_MARKS = {Need.DB: pytest.mark.db, Need.MODEL: pytest.mark.model}
_INDEX = sample_index()


def _cases() -> list[object]:
    return [
        pytest.param(
            name,
            marks=[_MARKS[need] for need in sorted(_REGISTRY.get(STEP, name).needs)],
            id=name,
        )
        for name in _REGISTRY.names(STEP)
    ]


@pytest.fixture(params=_cases())
def step(request: pytest.FixtureRequest) -> Step:
    name: str = request.param
    return _REGISTRY.get(STEP, name).load().create_with_contract_params()


def _indexes(step: Step, index: FakeDenseIndex = _INDEX) -> dict[str, DenseIndex]:
    # Only the indexes the step names, so reading another one fails.
    return dict.fromkeys(step.indexes, index)


def _query(text: str, encoders: Sequence[EncoderSpec] = (FAKE_ENCODER,)) -> Query:
    built = {e.key: fake_encoder.FACTORY.create(e.params, "test") for e in encoders}
    return QueryAnalyzer(built, SimplemmaDetector()).analyze(text, None)


def _input_units(step: Step) -> list[RankedUnit]:
    for unit in RankedUnit:
        units = [unit] * len(step.inputs)
        try:
            step.find_output_unit(units)
        except ConfigurationError:
            continue
        return units
    pytest.fail("the step reads neither chunks nor theses")


def _inputs(step: Step, chunks: ChunkRanking) -> list[Ranking]:
    theses = rank_by_best_chunk(chunks)
    return [chunks if unit is RankedUnit.CHUNKS else theses for unit in _input_units(step)]


def _nearest(index: FakeDenseIndex, vector: Vector, count: int) -> ChunkRanking:
    return rank_nearest_chunks(index.find_nearest(vector, count))


def _run(step: Step, text: str = "sluneční energie v bateriích") -> Ranking:
    query = _query(text)
    vector: Vector = query.find_embedding(FAKE_ENCODER)
    return step.run(query, _inputs(step, _nearest(_INDEX, vector, 6)), _indexes(step))


def test_step_returns_what_it_declares(step: Step) -> None:
    ranks = RankedUnit.CHUNKS if isinstance(_run(step), ChunkRanking) else RankedUnit.THESES
    assert ranks is step.find_output_unit(_input_units(step))


def test_step_ranks_by_score_and_breaks_ties_by_id(step: Step) -> None:
    ranking = _run(step, "Dějiny pivovarnictví v jižních Čechách")
    if isinstance(ranking, ChunkRanking):
        chunks = [(-c.score, c.chunk_id) for c in ranking.candidates]
        assert chunks == sorted(chunks)
    else:
        theses = [(-t.score, t.thesis_id) for t in ranking.candidates]
        assert theses == sorted(theses)


def test_same_query_gives_the_same_ranking(step: Step) -> None:
    assert _run(step) == _run(step)


def test_step_returns_only_theses_that_it_got_or_found(step: Step) -> None:
    ranking = _run(step)
    known = {chunk.thesis_id for chunk in SAMPLE_CHUNKS}
    found = (
        {c.thesis_id for c in ranking.candidates}
        if isinstance(ranking, ChunkRanking)
        else {t.thesis_id for t in ranking.candidates}
    )
    assert found <= known


def test_nothing_in_gives_nothing_out(step: Step) -> None:
    query = _query("sluneční energie")
    empty = _inputs(step, ChunkRanking(()))
    ranking = step.run(query, empty, _indexes(step, FakeDenseIndex([])))
    assert ranking.candidates == ()


def test_step_reads_only_the_embeddings_of_its_indexes(step: Step) -> None:
    # An encoder other than the one the other tests use, so a step that ignores it fails.
    other = EncoderSpec(FAKE_ENCODER.name, {"dimension": 32})
    index = FakeDenseIndex(SAMPLE_CHUNKS, encoder=other)
    inputs = _inputs(
        step, _nearest(index, _query("sluneční energie", [other]).find_embedding(other), 6)
    )
    indexes = _indexes(step, index)
    query = _query("sluneční energie", [index.encoder for index in indexes.values()])
    step.run(query, inputs, indexes)


def test_theses_keep_the_chunks_behind_them() -> None:
    ranking = rank_by_best_chunk(
        _nearest(_INDEX, _query("pivovarnictví").find_embedding(FAKE_ENCODER), 9)
    )
    assert isinstance(ranking, ThesisRanking)
    assert all(t.chunks and t.chunks[0].score == t.score for t in ranking.candidates)
