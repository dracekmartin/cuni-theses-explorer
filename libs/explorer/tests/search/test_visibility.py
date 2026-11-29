from hypothesis import given
from hypothesis import strategies as st

from explorer.domain import AccessStatus, ChunkId, ThesisAccess, ThesisId, Version
from explorer.search.candidates import ChunkSource, ScoredChunk, ScoredThesis, ThesisRanking
from explorer.search.visibility import hide_unpublished
from explorer.testing.fake_access import FakeAccess


def _thesis(thesis_id: str, score: float, version: int = 1, *sources: ChunkSource) -> ScoredThesis:
    chunks = tuple(
        ScoredChunk(ChunkId(i), ThesisId(thesis_id), Version(version), source, score - i / 100)
        for i, source in enumerate(sources)
    )
    return ScoredThesis(ThesisId(thesis_id), Version(version), score, chunks)


def _shown_ids(ranking: ThesisRanking, access: FakeAccess) -> list[str]:
    candidates = hide_unpublished(
        ranking, access([t.thesis_id for t in ranking.candidates])
    ).candidates
    return [t.thesis_id for t in candidates]


def test_public_theses_stay_in_their_order() -> None:
    ranking = ThesisRanking.from_theses([_thesis("fake-a", 0.9, 1, "body"), _thesis("fake-b", 0.5)])
    assert _shown_ids(ranking, FakeAccess("fake-a", "fake-b")) == ["fake-a", "fake-b"]


def test_withdrawn_thesis_and_one_the_catalog_lacks_are_dropped() -> None:
    ranking = ThesisRanking.from_theses([_thesis("fake-a", 0.9), _thesis("fake-b", 0.5)])
    access = FakeAccess("fake-a")
    access.set("fake-a", status=AccessStatus.WITHDRAWN)
    assert _shown_ids(ranking, access) == []


def test_older_version_is_dropped() -> None:
    ranking = ThesisRanking.from_theses([_thesis("fake-a", 0.9, 1, "body")])
    access = FakeAccess()
    access.set("fake-a", version=2)
    assert _shown_ids(ranking, access) == []


def test_locked_text_hides_body_chunks_and_keeps_metadata() -> None:
    ranking = ThesisRanking.from_theses(
        [_thesis("fake-a", 0.9, 1, "body"), _thesis("fake-b", 0.5, 1, "body", "metadata")]
    )
    access = FakeAccess()
    access.set("fake-a", status=AccessStatus.TEXT_LOCKED)
    access.set("fake-b", status=AccessStatus.TEXT_LOCKED)
    shown = hide_unpublished(ranking, access([ThesisId("fake-a"), ThesisId("fake-b")])).candidates
    assert [t.thesis_id for t in shown] == ["fake-b"]
    assert [c.source for c in shown[0].chunks] == ["metadata"]
    assert shown[0].score == 0.5


def test_locked_text_keeps_a_thesis_found_without_chunks() -> None:
    ranking = ThesisRanking.from_theses([_thesis("fake-a", 0.9)])
    access = FakeAccess()
    access.set("fake-a", status=AccessStatus.TEXT_LOCKED)
    assert _shown_ids(ranking, access) == ["fake-a"]


def test_chunk_of_another_version_is_dropped() -> None:
    old = ScoredChunk(ChunkId(1), ThesisId("fake-a"), Version(1), "body", 0.9)
    new = ScoredChunk(ChunkId(2), ThesisId("fake-a"), Version(2), "body", 0.8)
    ranking = ThesisRanking.from_theses(
        [ScoredThesis(ThesisId("fake-a"), Version(2), 0.9, (old, new))]
    )
    access = FakeAccess()
    access.set("fake-a", version=2)
    shown = hide_unpublished(ranking, access([ThesisId("fake-a")])).candidates
    assert [c.chunk_id for c in shown[0].chunks] == [2]


_SOURCES: st.SearchStrategy[ChunkSource] = st.sampled_from(["body", "metadata"])


@st.composite
def _ranking_and_access(draw: st.DrawFn) -> tuple[ThesisRanking, dict[ThesisId, ThesisAccess]]:
    theses: list[ScoredThesis] = []
    access: dict[ThesisId, ThesisAccess] = {}
    names = draw(st.lists(st.sampled_from(["fake-a", "fake-b", "fake-c", "fake-d"]), unique=True))
    chunk_ids = iter(range(1000))
    for name in names:
        thesis_id = ThesisId(name)
        drawn = draw(st.lists(st.tuples(st.integers(1, 2), _SOURCES), max_size=3))
        chunks = tuple(
            ScoredChunk(ChunkId(next(chunk_ids)), thesis_id, Version(version), source, 0.5)
            for version, source in drawn
        )
        version = Version(draw(st.integers(1, 2)))
        theses.append(ScoredThesis(thesis_id, version, draw(st.floats(0, 1)), chunks))
        status = draw(st.sampled_from([None, *AccessStatus]))
        if status is not None:
            access[thesis_id] = ThesisAccess(Version(draw(st.integers(1, 2))), status)
    return ThesisRanking.from_theses(theses), access


@given(_ranking_and_access())
def test_guard_shows_only_what_dspace_publishes_now(
    case: tuple[ThesisRanking, dict[ThesisId, ThesisAccess]],
) -> None:
    ranking, access = case
    shown = hide_unpublished(ranking, access).candidates
    kept = {thesis.thesis_id: thesis for thesis in shown}
    assert [t.thesis_id for t in shown] == [
        t.thesis_id for t in ranking.candidates if t.thesis_id in kept
    ]
    for thesis in ranking.candidates:
        now = access.get(thesis.thesis_id)
        public = (
            now is not None
            and now.status is not AccessStatus.WITHDRAWN
            and now.version == thesis.version
        )
        allowed = tuple(
            chunk
            for chunk in thesis.chunks
            if now is not None
            and chunk.version == now.version
            and not (chunk.source == "body" and now.status is AccessStatus.TEXT_LOCKED)
        )
        expected = public and (not thesis.chunks or bool(allowed))
        assert (thesis.thesis_id in kept) is expected
        if expected:
            assert kept[thesis.thesis_id].chunks == allowed
