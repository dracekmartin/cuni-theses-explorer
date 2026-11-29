"""What the catalog derives from a record: the fields of a result, the body and the content."""

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass

from explorer.domain import ThesisFile, ThesisRecord

# Fields that change with access. A change in them makes no new version.
ACCESS_FIELDS = frozenset({"uk.file-availability", "uk.embargo.reason", "dc.date.embargoEndDate"})
BODY_DESCRIPTION = "Text práce"


@dataclass(frozen=True, slots=True)
class Card:
    """The fields that a result shows, besides the link to DSpace."""

    title: str
    title_language: str | None
    authors: tuple[str, ...]
    year: int | None
    faculty: str | None
    thesis_type: str | None
    defence_status: str | None


def build_card(record: ThesisRecord) -> Card:
    """Return the fields of a result from the metadata of a record."""
    title = next((item for item in record.metadata if item.field == "dc.title"), None)
    issued = record.first("dc.date.issued") or ""
    faculty = (
        record.first("uk.faculty-name.cs")
        or _find_in_language(record, "dc.description.faculty", "cs")
        or record.first("dc.description.faculty")
    )
    return Card(
        title=title.value if title else "",
        title_language=shorten_language(title.language) if title else None,
        authors=tuple(item.value for item in record.metadata if item.field == "dc.creator"),
        year=int(issued[:4]) if issued[:4].isdigit() else None,
        faculty=faculty,
        thesis_type=record.first("dc.type"),
        defence_status=record.first("uk.thesis.defenceStatus"),
    )


def hash_content(record: ThesisRecord) -> str:
    """Return a hash of the metadata and the files of a record, without the fields of access.

    The order of the values does not count, because DSpace may save them in another order.
    """
    metadata = [
        _to_json([item.field, item.value, item.language])
        for item in record.metadata
        if item.field not in ACCESS_FIELDS
    ]
    files = [
        _to_json(
            [
                file.bundle,
                file.sequence,
                file.name,
                file.description,
                file.format,
                file.size,
                file.url,
                file.md5,
            ]
        )
        for file in record.files
    ]
    # Sorted as text, because None and a string cannot be compared.
    canonical = _to_json([sorted(metadata), sorted(files)])
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def read_access_fields(record: ThesisRecord) -> dict[str, object]:
    """Return the fields of a record that decide its access, for the catalog to keep."""
    return {
        "drm": record.access,
        "file_availability": record.first("uk.file-availability"),
        "embargo_reason": record.first("uk.embargo.reason"),
        "embargo_end": record.first("dc.date.embargoEndDate"),
        "files": {str(file.sequence): file.access for file in record.files if file.access},
    }


def find_body_file(files: Iterable[ThesisFile]) -> ThesisFile | None:
    """Return the text file that DSpace extracted from the body of the thesis, if there is one.

    The body is the PDF described as "Text práce". Only a record without such a description
    takes the PDF with the largest text, so that a review or an attachment never stands in.
    """
    files = tuple(files)
    pdfs = [f for f in files if f.bundle == "ORIGINAL" and f.format == "application/pdf"]
    texts = {f.name: f for f in files if f.bundle == "TEXT"}
    described = [pdf for pdf in pdfs if pdf.description == BODY_DESCRIPTION]
    paired = [texts[pdf.name + ".txt"] for pdf in described or pdfs if pdf.name + ".txt" in texts]
    return max(paired, key=lambda text: text.size, default=None)


def shorten_language(code: str | None) -> str | None:
    """Return the two letters of a language that DSpace writes as `cs_CZ`, `en-US` or `cs`."""
    if not code:
        return None
    return code.replace("-", "_").split("_")[0].strip().lower() or None


def _to_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _find_in_language(record: ThesisRecord, field: str, language: str) -> str | None:
    return next(
        (
            item.value
            for item in record.metadata
            if item.field == field and shorten_language(item.language) == language
        ),
        None,
    )
