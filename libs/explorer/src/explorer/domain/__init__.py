"""Domain types that the whole core shares: errors, ids, languages and thesis records."""

from explorer.domain.errors import (
    ConfigurationError,
    ExplorerError,
    InvalidRequest,
    NotFound,
    Unavailable,
)
from explorer.domain.ids import ChunkId, ThesisId, Version
from explorer.domain.languages import Language
from explorer.domain.theses import (
    AccessStatus,
    MetadataValue,
    RecordPage,
    ThesisAccess,
    ThesisFile,
    ThesisRecord,
)

__all__ = [
    "AccessStatus",
    "ChunkId",
    "ConfigurationError",
    "ExplorerError",
    "InvalidRequest",
    "Language",
    "MetadataValue",
    "NotFound",
    "RecordPage",
    "ThesisAccess",
    "ThesisFile",
    "ThesisId",
    "ThesisRecord",
    "Unavailable",
    "Version",
]
