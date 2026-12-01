"""Domain types that the whole core shares: errors, ids, languages and thesis records."""

from explorer.domain.errors import (
    ConfigurationError,
    ExplorerError,
    InvalidRequest,
    NotFound,
    Unavailable,
)
from explorer.domain.ids import ChunkId, ThesisId, Version, VersionKey
from explorer.domain.languages import Language, shorten_language
from explorer.domain.theses import (
    AccessStatus,
    BodyText,
    MetadataValue,
    RecordPage,
    ThesisAccess,
    ThesisFile,
    ThesisRecord,
    find_body_file,
)

__all__ = [
    "AccessStatus",
    "BodyText",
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
    "VersionKey",
    "find_body_file",
    "shorten_language",
]
