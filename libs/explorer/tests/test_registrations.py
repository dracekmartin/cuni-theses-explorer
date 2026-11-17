from explorer.models.embedding import EMBEDDING
from explorer.registrations import builtin_registry


def test_fake_encoder_is_registered_as_a_fake_model_that_needs_nothing() -> None:
    registration = builtin_registry().get(EMBEDDING, "embed.fake-hash.v1")
    assert registration.fake
    assert registration.needs == frozenset()
