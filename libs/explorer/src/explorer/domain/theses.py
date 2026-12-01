"""Thesis records as the harvester reads them from DSpace, and their access status."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from explorer.domain.ids import ThesisId, Version

BODY_DESCRIPTION = "Text práce"


@dataclass(frozen=True, slots=True)
class MetadataValue:
    """One value of a metadata field, such as `dc.title`, in the language DSpace gives it."""

    field: str
    value: str
    # As DSpace writes it, such as `cs_CZ`, or None for a value without a language.
    language: str | None


@dataclass(frozen=True, slots=True)
class ThesisFile:
    """A file of the bundles ORIGINAL (the PDFs) or TEXT (the text DSpace extracted from them)."""

    bundle: str
    # The sequence number of the file within its record, part of its address.
    sequence: int
    name: str
    description: str | None
    format: str | None
    size: int
    url: str
    md5: str | None
    # The access of the file itself, such as `open access`, when DSpace gives one.
    access: str | None


def find_body_file(files: Iterable[ThesisFile]) -> ThesisFile | None:
    """Return the text file that DSpace extracted from the body of the thesis, or None.

    The body is the PDF described as "Text práce", and its text file has the name of the PDF
    with `.txt` added. When no PDF has that description, every PDF of the record is
    a candidate. Of the candidates with a text file, the one with the largest text wins, so
    that the thesis wins over a shorter review or attachment.
    """
    files = tuple(files)
    pdfs = [f for f in files if f.bundle == "ORIGINAL" and f.format == "application/pdf"]
    texts = {f.name: f for f in files if f.bundle == "TEXT"}
    described = [pdf for pdf in pdfs if pdf.description == BODY_DESCRIPTION]
    paired = [texts[pdf.name + ".txt"] for pdf in described or pdfs if pdf.name + ".txt" in texts]
    return max(paired, key=lambda text: text.size, default=None)


@dataclass(frozen=True, slots=True)
class ThesisRecord:
    """One record of a thesis in OAI-PMH, as it was at its datestamp."""

    thesis_id: ThesisId
    datestamp: datetime
    # OAI announces a removed record with a header only, without metadata and files.
    deleted: bool
    collection: str | None
    metadata: tuple[MetadataValue, ...]
    files: tuple[ThesisFile, ...]
    # The access of the whole record, such as `restricted access`, when DSpace gives one.
    access: str | None

    def first(self, field: str) -> str | None:
        """Return the first value of a metadata field, or None when the record lacks it."""
        return next((item.value for item in self.metadata if item.field == field), None)


@dataclass(frozen=True, slots=True)
class RecordPage:
    """One page of records, with the token that asks for the next page, None on the last one."""

    records: tuple[ThesisRecord, ...]
    token: str | None
    # How many records the whole list has, when the server says it.
    size: int | None = None


class AccessStatus(StrEnum):
    """What DSpace publishes of a thesis now."""

    PUBLIC = "public"
    # The metadata stays public, the text of the thesis does not.
    TEXT_LOCKED = "text locked"
    # DSpace no longer shows the thesis at all.
    WITHDRAWN = "withdrawn"


@dataclass(frozen=True, slots=True)
class ThesisAccess:
    """The current version of a thesis in the catalog and what DSpace publishes of it."""

    version: Version
    status: AccessStatus


@dataclass(frozen=True, slots=True)
class BodyText:
    """The text file that DSpace extracted from the body PDF of a public thesis version.

    `size` and `md5` come from the catalog, and `md5` is None when DSpace gave none.
    """

    thesis_id: ThesisId
    version: Version
    url: str
    size: int
    md5: str | None
