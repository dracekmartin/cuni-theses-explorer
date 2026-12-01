"""Ids of theses and chunks, which the parts of the core pass to each other."""

from typing import NewType

ThesisId = NewType("ThesisId", str)
"""The handle of a thesis in DSpace, such as `20.500.11956/184050`, or `fake-0001` in tests."""

ChunkId = NewType("ChunkId", int)
"""The id of a chunk within one chunking."""

Version = NewType("Version", int)
"""The number of a version of a thesis in the catalog, counted from 1 for each thesis."""

type VersionKey = tuple[ThesisId, Version]
"""One version of one thesis, such as `("fake-0001", 2)`."""
