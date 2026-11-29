from hypothesis import given
from hypothesis import strategies as st

from explorer.domain import ChunkId, ThesisId, Version
from explorer.search.aggregate import rank_by_best_chunk
from explorer.search.candidates import ChunkRanking, ScoredChunk


def _chunk(chunk_id: int, thesis_id: str, score: float) -> ScoredChunk:
    return ScoredChunk(ChunkId(chunk_id), ThesisId(thesis_id), Version(1), "body", score)


def test_thesis_ranks_by_its_best_chunk() -> None:
    chunks = ChunkRanking.from_chunks(
        [
            _chunk(1, "fake-a", 0.9),
            _chunk(2, "fake-b", 0.8),
            _chunk(3, "fake-a", 0.7),
            _chunk(4, "fake-c", 0.6),
        ]
    )
    theses = rank_by_best_chunk(chunks).candidates
    assert [(t.thesis_id, t.score) for t in theses] == [
        ("fake-a", 0.9),
        ("fake-b", 0.8),
        ("fake-c", 0.6),
    ]
    assert [c.chunk_id for c in theses[0].chunks] == [1, 3]


def test_tie_goes_to_the_lower_id_of_the_thesis() -> None:
    chunks = ChunkRanking.from_chunks([_chunk(1, "fake-b", 0.5), _chunk(2, "fake-a", 0.5)])
    assert [t.thesis_id for t in rank_by_best_chunk(chunks).candidates] == ["fake-a", "fake-b"]


# Few theses and scores, so that theses share chunks and scores tie.
_CHUNKS = st.lists(
    st.tuples(
        st.sampled_from(["fake-a", "fake-b", "fake-c", "fake-d"]),
        st.sampled_from([0.1, 0.4, 0.4, 0.7, 0.95]),
    ),
    max_size=30,
)


@given(_CHUNKS)
def test_order_of_theses_follows_their_best_chunks(drawn: list[tuple[str, float]]) -> None:
    chunks = ChunkRanking.from_chunks(
        _chunk(i, thesis, score) for i, (thesis, score) in enumerate(drawn)
    )
    theses = rank_by_best_chunk(chunks).candidates
    best = {thesis: max(s for t, s in drawn if t == thesis) for thesis, _ in drawn}
    assert [(t.thesis_id, t.score) for t in theses] == sorted(
        best.items(), key=lambda pair: (-pair[1], pair[0])
    )
    for thesis in theses:
        own = [c for c in chunks.candidates if c.thesis_id == thesis.thesis_id]
        assert thesis.chunks == tuple(own)
