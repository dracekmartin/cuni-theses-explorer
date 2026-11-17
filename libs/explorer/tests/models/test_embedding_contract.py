"""What every embedding model in the registry promises."""

import numpy as np
import pytest

from explorer.models.embedding import EMBEDDING, EmbeddingProvider, Vectors
from explorer.registrations import builtin_registry
from explorer.registry import Need

_REGISTRY = builtin_registry()
_MARKS = {Need.DB: pytest.mark.db, Need.MODEL: pytest.mark.model}
# Written for the tests: Czech, Slovak, English, and an empty text.
_TEXTS = (
    "Ukládání sluneční energie do baterií.",
    "Ukladanie slnečnej energie v batériách.",
    "Storing solar energy in batteries.",
    "",
)
# The same text on the same device may differ in the last bits.
_SAME = 0.999


def _cases() -> list[object]:
    return [
        pytest.param(
            name,
            marks=[_MARKS[need] for need in sorted(_REGISTRY.get(EMBEDDING, name).needs)],
            id=name,
        )
        for name in _REGISTRY.names(EMBEDDING)
    ]


@pytest.fixture(scope="module", params=_cases())
def provider(request: pytest.FixtureRequest) -> EmbeddingProvider:
    # Loaded here, not when the cases are collected, so a deselected model never loads torch.
    name: str = request.param
    return _REGISTRY.get(EMBEDDING, name).load().create_with_contract_params()


def _cosines(first: Vectors, second: Vectors) -> Vectors:
    return np.sum(first * second, axis=1)


def test_one_float32_vector_per_text_with_the_declared_dimension(
    provider: EmbeddingProvider,
) -> None:
    for vectors in (provider.embed_queries(_TEXTS), provider.embed_chunks(_TEXTS)):
        assert vectors.shape == (len(_TEXTS), provider.dimension)
        assert vectors.dtype == np.float32


def test_vectors_have_length_one(provider: EmbeddingProvider) -> None:
    for vectors in (provider.embed_queries(_TEXTS), provider.embed_chunks(_TEXTS)):
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3)


def test_same_text_gives_the_same_vector(provider: EmbeddingProvider) -> None:
    cosines = _cosines(provider.embed_chunks(_TEXTS), provider.embed_chunks(_TEXTS))
    assert np.all(cosines >= _SAME)


def test_vector_does_not_depend_on_the_other_texts_of_a_batch(
    provider: EmbeddingProvider,
) -> None:
    alone = np.vstack([provider.embed_chunks([text]) for text in _TEXTS])
    assert np.all(_cosines(provider.embed_chunks(_TEXTS), alone) >= _SAME)


def test_no_texts_give_no_vectors(provider: EmbeddingProvider) -> None:
    assert provider.embed_queries([]).shape == (0, provider.dimension)
    assert provider.embed_chunks([]).shape == (0, provider.dimension)
