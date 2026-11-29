from explorer.models.embedding import EMBEDDING
from explorer.registrations import builtin_registry
from explorer.search.steps import STEP


def test_fake_encoder_is_registered_as_a_fake_model_that_needs_nothing() -> None:
    registration = builtin_registry().get(EMBEDDING, "embed.fake-hash.v1")
    assert registration.fake
    assert registration.needs == frozenset()


def test_steps_of_the_search_are_real_parts_that_need_nothing() -> None:
    registry = builtin_registry()
    assert registry.names(STEP) == ("aggregate.best.v1", "source.dense.v1")
    for name in registry.names(STEP):
        registration = registry.get(STEP, name)
        assert not registration.fake
        assert registration.needs == frozenset()
