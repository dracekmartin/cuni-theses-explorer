"""The parts of the core under their names. A new part of the core adds one line here."""

from explorer.models.embedding import EMBEDDING
from explorer.registry import Registry
from explorer.testing import fake_encoder


def builtin_registry() -> Registry:
    """Return the registry with the parts of the core and those of installed packages."""
    registry = Registry()
    registry.add(EMBEDDING, "embed.fake-hash.v1", fake_encoder.FACTORY)
    registry.add_entry_points(EMBEDDING)
    return registry
