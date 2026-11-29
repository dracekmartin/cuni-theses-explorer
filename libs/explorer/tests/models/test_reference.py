from collections.abc import Sequence

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from explorer.domain import ConfigurationError
from explorer.models.embedding import Vectors
from explorer.models.reference import (
    REFERENCE_TEXTS,
    ReferenceOutput,
    ReferenceOutputs,
    TextKind,
    check_reference_outputs,
    compute_reference_outputs,
)
from explorer.testing.fake_encoder import FakeEncoder, FakeEncoderParams

_ENCODER = FakeEncoder(FakeEncoderParams(dimension=64))


class _QueriesWithAPrefix(FakeEncoder):
    """Embeds a query with a word in front, like an encoder with a query prompt."""

    def embed_queries(self, texts: Sequence[str]) -> Vectors:
        return super().embed_queries([f"query: {text}" for text in texts])


def _replace(
    reference: ReferenceOutputs, position: int, vector: Sequence[float]
) -> ReferenceOutputs:
    outputs = list(reference.outputs)
    outputs[position] = outputs[position].model_copy(update={"vector": tuple(vector)})
    return ReferenceOutputs(outputs=tuple(outputs))


def test_encoder_passes_with_its_own_outputs() -> None:
    check_reference_outputs(_ENCODER, compute_reference_outputs(_ENCODER), "test")


def test_texts_cover_queries_and_chunks_in_czech_slovak_and_english() -> None:
    kinds = [kind for kind, _ in REFERENCE_TEXTS]
    assert kinds.count("query") == 3
    assert kinds.count("chunk") == 4


def test_changed_vector_is_named_by_its_position_and_kind_without_its_text() -> None:
    reference = compute_reference_outputs(_ENCODER)
    flipped = [-value for value in reference.outputs[4].vector]
    with pytest.raises(ConfigurationError, match=r"output 4 \(chunk\) has -1\.0000") as caught:
        check_reference_outputs(_ENCODER, _replace(reference, 4, flipped), "test")
    assert reference.outputs[4].text not in str(caught.value)


def test_vector_that_moved_a_little_still_passes() -> None:
    reference = compute_reference_outputs(_ENCODER)
    vector = np.array(reference.outputs[0].vector)
    # A change in the fourth decimal, about what float16 on a GPU gives.
    moved = vector + 0.0002 * np.sign(vector)
    check_reference_outputs(_ENCODER, _replace(reference, 0, moved.tolist()), "test")


def test_queries_are_embedded_as_queries_and_chunks_as_chunks() -> None:
    prefixed = _QueriesWithAPrefix(FakeEncoderParams(dimension=64))
    reference = compute_reference_outputs(prefixed)
    check_reference_outputs(prefixed, reference, "test")
    with pytest.raises(ConfigurationError) as caught:
        check_reference_outputs(_ENCODER, reference, "test")
    named = str(caught.value)
    assert "(query)" in named
    assert "(chunk)" not in named


class _BrokenEncoder(FakeEncoder):
    """Gives vectors of one value, such as NaN after an overflow in float16."""

    def __init__(self, value: float) -> None:
        super().__init__(FakeEncoderParams(dimension=64))
        self._value = value

    def embed_queries(self, texts: Sequence[str]) -> Vectors:
        return np.full((len(texts), self.dimension), self._value, dtype=np.float32)

    def embed_chunks(self, texts: Sequence[str]) -> Vectors:
        return self.embed_queries(texts)


@pytest.mark.parametrize("value", [float("nan"), 0.0], ids=["nan", "zero"])
def test_nan_or_zero_vectors_fail_the_check(value: float) -> None:
    with pytest.raises(ConfigurationError, match="output 0 \\(query\\) has nan"):
        check_reference_outputs(_BrokenEncoder(value), compute_reference_outputs(_ENCODER), "test")


def test_stored_nan_is_refused() -> None:
    with pytest.raises(ValueError, match="finite"):
        ReferenceOutput(kind="chunk", text="x", vector=(0.5, float("nan")))


def test_other_dimension_is_a_configuration_error() -> None:
    reference = compute_reference_outputs(FakeEncoder(FakeEncoderParams(dimension=32)))
    with pytest.raises(ConfigurationError, match="dimension 32, the encoder gives 64"):
        check_reference_outputs(_ENCODER, reference, "test")


def test_reference_without_outputs_is_refused() -> None:
    with pytest.raises(ValueError, match="outputs"):
        ReferenceOutputs(outputs=())


def test_stored_vectors_are_rounded() -> None:
    output = compute_reference_outputs(_ENCODER).outputs[0]
    assert all(round(value, 6) == value for value in output.vector)
    assert isinstance(output, ReferenceOutput)


_KINDS: st.SearchStrategy[TextKind] = st.sampled_from(["query", "chunk"])


@given(st.lists(st.tuples(_KINDS, st.text(max_size=200)), min_size=1, max_size=8))
def test_any_texts_pass_against_the_outputs_they_gave(
    texts: list[tuple[TextKind, str]],
) -> None:
    check_reference_outputs(_ENCODER, compute_reference_outputs(_ENCODER, texts), "test")
