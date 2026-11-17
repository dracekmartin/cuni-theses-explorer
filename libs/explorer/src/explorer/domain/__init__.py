"""Domain types that the whole core shares: errors, ids and languages."""

from explorer.domain.errors import (
    ConfigurationError,
    ExplorerError,
    InvalidRequest,
    NotFound,
    Unavailable,
)
from explorer.domain.ids import ChunkId, ThesisId
from explorer.domain.languages import Language

__all__ = [
    "ChunkId",
    "ConfigurationError",
    "ExplorerError",
    "InvalidRequest",
    "Language",
    "NotFound",
    "ThesisId",
    "Unavailable",
]
