import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from explorer.domain import ConfigurationError
from explorer.testing.fake_encoder import FACTORY, FakeEncoder, FakeEncoderParams

_ENCODER = FakeEncoder(FakeEncoderParams(dimension=256))


@given(st.lists(st.text(), max_size=5))
def test_every_vector_has_length_one(texts: list[str]) -> None:
    vectors = _ENCODER.embed_chunks(texts)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-5)


@given(st.text())
def test_same_text_gives_the_same_vector_in_another_encoder(text: str) -> None:
    other = FakeEncoder(FakeEncoderParams(dimension=256))
    np.testing.assert_array_equal(_ENCODER.embed_queries([text]), other.embed_chunks([text]))


def test_word_lands_in_the_same_dimension_in_every_process() -> None:
    # Computed once from the digest. hash() would give another dimension in every process.
    vector = _ENCODER.embed_queries(["energie"])[0]
    assert vector[125] == 1.0


def test_composed_and_decomposed_accents_give_the_same_vector() -> None:
    composed, decomposed = _ENCODER.embed_queries(["sluneční", "sluneční"])
    np.testing.assert_array_equal(composed, decomposed)


def test_texts_that_share_words_are_closer() -> None:
    query, near, far = _ENCODER.embed_chunks(
        ["solar energy storage", "storage of solar energy in batteries", "medieval castles"]
    )
    assert float(query @ near) > float(query @ far)


def test_letter_case_does_not_change_the_vector() -> None:
    upper, lower = _ENCODER.embed_queries(["Sluneční Energie", "sluneční energie"])
    np.testing.assert_array_equal(upper, lower)


def test_dimension_below_two_is_a_configuration_error() -> None:
    with pytest.raises(ConfigurationError, match="dimension"):
        FACTORY.check({"dimension": 1}, "index.toml")
