from typing import override

import pytest

from explorer.indexes.dense import NearestChunk
from explorer.models.embedding import Vector
from explorer.search.analysis import QueryAnalyzer
from explorer.search.dense import DenseParams, DenseSource
from explorer.testing import fake_encoder
from explorer.testing.fake_index import FAKE_ENCODER, SAMPLE_CHUNKS, FakeDenseIndex
from explorer.texts.languages import SimplemmaDetector


class _RecordingIndex(FakeDenseIndex):
    def __init__(self) -> None:
        super().__init__(SAMPLE_CHUNKS)
        self.requests: list[tuple[int, int | None]] = []

    @override
    def find_nearest(
        self, vector: Vector, count: int, ef_search: int | None = None
    ) -> tuple[NearestChunk, ...]:
        self.requests.append((count, ef_search))
        return super().find_nearest(vector, count, ef_search)


@pytest.mark.parametrize("ef_search", [None, 400])
def test_step_asks_the_index_for_its_depth_with_its_candidate_list(
    ef_search: int | None,
) -> None:
    index = _RecordingIndex()
    step = DenseSource(DenseParams(index="chunks.fake", depth=3, ef_search=ef_search))
    encoder = fake_encoder.FACTORY.create(FAKE_ENCODER.params, "test")
    query = QueryAnalyzer({FAKE_ENCODER.key: encoder}, SimplemmaDetector()).analyze("pivo", None)
    step.run(query, [], {"chunks.fake": index})
    assert index.requests == [(3, ef_search)]
