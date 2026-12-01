"""The parts of the core under their names. A new part of the core adds one line here."""

from explorer.indexes import dense as dense_index
from explorer.indexes.builders import INDEX_BUILDER
from explorer.models.embedding import EMBEDDING
from explorer.registry import Registry
from explorer.search import aggregate, dense
from explorer.search.steps import STEP
from explorer.testing import fake_encoder
from explorer.texts import languages


def builtin_registry() -> Registry:
    """Return the registry with the parts of the core and those of installed packages."""
    registry = Registry()
    registry.add(EMBEDDING, "embed.fake-hash.v1", fake_encoder.FACTORY)
    registry.add_entry_points(EMBEDDING)
    registry.add(STEP, "source.dense.v1", dense.FACTORY)
    registry.add(STEP, "aggregate.best.v1", aggregate.FACTORY)
    registry.add(INDEX_BUILDER, "index.dense.v1", dense_index.FACTORY)
    registry.add(languages.LANGUAGE, "language.simplemma.v1", languages.FACTORY)
    return registry
