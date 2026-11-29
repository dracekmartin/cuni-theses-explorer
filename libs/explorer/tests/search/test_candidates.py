import pytest

from explorer.domain import ChunkId, ThesisId, Version
from explorer.search.candidates import ChunkRanking, ScoredChunk, ScoredThesis, ThesisRanking


def _chunk(chunk_id: int, score: float) -> ScoredChunk:
    return ScoredChunk(ChunkId(chunk_id), ThesisId("fake-a"), Version(1), "body", score)


def _thesis(thesis_id: str, score: float) -> ScoredThesis:
    return ScoredThesis(ThesisId(thesis_id), Version(1), score)


def test_chunks_rank_by_score_and_a_tie_by_the_lower_id() -> None:
    ranking = ChunkRanking.from_chunks([_chunk(10, 0.5), _chunk(9, 0.5), _chunk(11, 0.8)])
    assert [c.chunk_id for c in ranking.candidates] == [11, 9, 10]


def test_theses_rank_by_score_and_a_tie_by_the_id() -> None:
    ranking = ThesisRanking.from_theses([_thesis("fake-b", 0.5), _thesis("fake-a", 0.5)])
    assert [t.thesis_id for t in ranking.candidates] == ["fake-a", "fake-b"]


def test_chunk_twice_in_a_ranking_is_refused() -> None:
    with pytest.raises(ValueError, match="twice"):
        ChunkRanking.from_chunks([_chunk(1, 0.5), _chunk(1, 0.4)])


def test_thesis_twice_in_a_ranking_is_refused() -> None:
    with pytest.raises(ValueError, match="twice"):
        ThesisRanking.from_theses([_thesis("fake-a", 0.5), _thesis("fake-a", 0.4)])


def test_keep_best_returns_the_best_chunks() -> None:
    ranking = ChunkRanking.from_chunks([_chunk(1, 0.1), _chunk(2, 0.9), _chunk(3, 0.5)])
    assert [c.chunk_id for c in ranking.keep_best(2).candidates] == [2, 3]
