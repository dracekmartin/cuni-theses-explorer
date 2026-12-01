import pytest

from explorer.domain import ConfigurationError
from explorer.models.embedding import EncoderSpec, Vector
from explorer.models.reference import check_reference_outputs
from explorer.testing import fake_encoder
from explorer.testing.fake_index import FAKE_ENCODER, FakeChunk, FakeCurrentBuilds, FakeDenseIndex


def _vector(text: str) -> Vector:
    return fake_encoder.FACTORY.create(FAKE_ENCODER.params, "test").embed_queries([text])[0]


def test_nearest_chunks_come_first_and_a_tie_goes_to_the_lower_id() -> None:
    index = FakeDenseIndex(
        [
            FakeChunk(3, "fake-b", "pivo a chmel"),
            FakeChunk(1, "fake-a", "sluneční energie"),
            FakeChunk(2, "fake-c", "pivo a chmel"),
        ]
    )
    found = index.find_nearest(_vector("pivo a chmel"), 2)
    assert [chunk.chunk_id for chunk in found] == [2, 3]


def test_fake_index_has_the_reference_outputs_of_its_encoder() -> None:
    encoder = fake_encoder.FACTORY.create(FAKE_ENCODER.params, "test")
    check_reference_outputs(encoder, FakeDenseIndex([]).reference_outputs, "test")


def test_fake_index_refuses_an_encoder_other_than_the_fake_one() -> None:
    with pytest.raises(ValueError, match=r"only with embed\.fake-hash\.v1"):
        FakeDenseIndex([], encoder=EncoderSpec("embed.bge-m3.v1"))


def test_unknown_index_has_no_build() -> None:
    with pytest.raises(ConfigurationError, match=r"'chunks\.missing' has no finished build"):
        FakeCurrentBuilds({}).find_dense_index("chunks.missing")


def test_builds_remember_the_names_they_were_asked() -> None:
    builds = FakeCurrentBuilds({}, every_name=FakeDenseIndex([]))
    builds.find_dense_index("chunks.one")
    builds.find_dense_index("chunks.two")
    assert builds.asked == {"chunks.one", "chunks.two"}
