"""`DspaceClient` reads every OAI-PMH answer with `parse_response`, which returns typed values.

OAI-PMH is the protocol in which digital libraries hand out their records. Each request
names a verb, such as ListRecords, and the answer is an XML document. A record is the
metadata and the file list of one thesis, and a set is a group of records, in DSpace one
collection. A record holds its metadata in xoai, the XML format of DSpace. xoai nests the
metadata as elements: schema, element, an optional qualifier, and innermost the language
(`none` when there is none), which holds the values. The names on the way down to the
language give the key of the field, such as `dc.title.translated`.
"""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import UTC, datetime

from explorer.domain import MetadataValue, ThesisFile, ThesisId, ThesisRecord

_OAI = "{http://www.openarchives.org/OAI/2.0/}"
_XOAI = "{http://www.lyncode.com/xoai}"
# Bundles group the files: ORIGINAL holds the PDF, TEXT the text that DSpace extracted from it.
_KEPT_BUNDLES = ("ORIGINAL", "TEXT")
# Elements of the metadata that are not fields of the thesis.
_NOT_FIELDS = ("bundles", "others", "repository", "license")


class BrokenResponse(ValueError):
    """A body that is not a whole OAI-PMH document, such as a cut-off one or an error page."""


@dataclass(frozen=True, slots=True)
class OaiResponse:
    """One OAI-PMH answer, which `parse_response` returns: its time, an error, records or sets.

    `error` is an OAI-PMH error code such as `noRecordsMatch`. A long list comes in pages,
    and `token`, the resumption token, asks for the next page. The last page has no token.
    `sets` holds pairs of the id of a set (its set spec) and its name, such as
    `("col_fake_theses", "Kvalifikační práce")`.
    """

    response_date: datetime
    error: str | None
    records: tuple[ThesisRecord, ...]
    sets: tuple[tuple[str, str], ...]
    token: str | None
    # How many records the whole list has, as the server announces it with a token.
    size: int | None = None
    # How many stale records `parse_response` left out.
    stale: int = 0


def parse_response(content: bytes) -> OaiResponse:
    """Return an answer to the verb Identify, ListSets or ListRecords as typed values.

    The handle is the id of a thesis in DSpace, such as `20.500.11956/184050`. The DSpace of
    Charles University lists a few theses twice: once with their handle and once under
    a stale record whose handle has whitespace around it. The stale record is left out,
    wherever it stands.

    Raises `BrokenResponse` for a body that is not an OAI-PMH document, and `ValueError` for
    a record whose structure the parser does not know.
    """
    root = _parse_document(content)
    try:
        response_date = _parse_timestamp(root.findtext(f"{_OAI}responseDate") or "")
    except ValueError as err:
        raise BrokenResponse(f"no valid responseDate: {err}") from None
    error = root.find(f"{_OAI}error")
    body = next((child for child in root if child.tag.startswith(_OAI + "List")), None)
    records: list[ThesisRecord] = []
    sets: list[tuple[str, str]] = []
    stale = 0
    if body is not None:
        for record in body.findall(f"{_OAI}record"):
            if _is_stale(record):
                stale += 1
            else:
                records.append(parse_record(record))
        sets = [
            (item.findtext(f"{_OAI}setSpec") or "", item.findtext(f"{_OAI}setName") or "")
            for item in body.findall(f"{_OAI}set")
        ]
    token = None if body is None else body.find(f"{_OAI}resumptionToken")
    size = None if token is None else token.get("completeListSize", "")
    return OaiResponse(
        response_date=response_date,
        error=None if error is None else error.get("code", "unknown"),
        records=tuple(records),
        sets=tuple(sets),
        # The last page carries the element without text.
        token=None if token is None else (token.text or "").strip() or None,
        size=int(size) if size is not None and size.isdigit() else None,
        stale=stale,
    )


def parse_record(record: ET.Element) -> ThesisRecord:
    """Return one record of a ListRecords answer as a `ThesisRecord`.

    The handle of the record, such as `20.500.11956/184050`, becomes the id of the thesis.
    A record that DSpace marks as deleted, or one without metadata, counts as deleted and
    has no metadata and no files.
    """
    header = record.find(f"{_OAI}header")
    if header is None:
        raise ValueError("a record without a header")
    handle = _read_raw_handle(header).strip()
    datestamp = header.findtext(f"{_OAI}datestamp")
    if not handle or datestamp is None:
        raise ValueError("a record without an identifier or a datestamp")
    collection = next(
        (
            spec.text
            for spec in header.findall(f"{_OAI}setSpec")
            if (spec.text or "").startswith("col_")
        ),
        None,
    )
    metadata = record.find(f"{_OAI}metadata/{_XOAI}metadata")
    deleted = header.get("status") == "deleted" or metadata is None
    values: list[MetadataValue] = []
    files: list[ThesisFile] = []
    others: dict[str, str] = {}
    if metadata is not None and not deleted:
        for top in metadata.findall(f"{_XOAI}element"):
            name = top.get("name", "")
            if name == "bundles":
                files = _read_files(top)
            elif name == "others":
                others = {
                    field.get("name", ""): field.text or ""
                    for field in top.findall(f"{_XOAI}field")
                }
            elif name not in _NOT_FIELDS:
                _collect_values(top, [name], values)
    return ThesisRecord(
        thesis_id=ThesisId(handle),
        datestamp=_parse_timestamp(datestamp),
        deleted=deleted,
        collection=collection,
        metadata=tuple(values),
        files=tuple(files),
        access=others.get("drm") or None,
    )


def _read_raw_handle(header: ET.Element) -> str:
    identifier = header.findtext(f"{_OAI}identifier") or ""
    # The identifier is oai:<repository>:<handle>, and the repository contains a colon too.
    return identifier.rsplit(":", 1)[-1]


def _is_stale(record: ET.Element) -> bool:
    header = record.find(f"{_OAI}header")
    if header is None:
        return False
    raw = _read_raw_handle(header)
    return raw != raw.strip() and raw.strip() != ""


def _parse_document(content: bytes) -> ET.Element:
    try:
        # expat refuses the expansion of nested entities, and ElementTree fetches no
        # external entity, so a hostile body cannot blow up or read files.
        root = ET.fromstring(content)  # noqa: S314
    except ET.ParseError as err:
        raise BrokenResponse(f"not XML: {err}") from None
    if root.tag != f"{_OAI}OAI-PMH":
        raise BrokenResponse("not an OAI-PMH document")
    return root


def _collect_values(element: ET.Element, path: list[str], values: list[MetadataValue]) -> None:
    for child in element.findall(f"{_XOAI}element"):
        name = child.get("name", "")
        texts = [
            field.text
            for field in child.findall(f"{_XOAI}field")
            if field.get("name") == "value" and field.text
        ]
        # Only the element of a language holds values, every element above it names the field.
        if texts:
            language = None if name == "none" else name
            values.extend(MetadataValue(".".join(path), text, language) for text in texts)
        else:
            _collect_values(child, [*path, name], values)


def _read_files(bundles: ET.Element) -> list[ThesisFile]:
    files: list[ThesisFile] = []
    for bundle in bundles.findall(f"{_XOAI}element"):
        bundle_name = bundle.findtext(f"{_XOAI}field[@name='name']")
        if bundle_name not in _KEPT_BUNDLES:
            continue
        for bitstream in bundle.iter(f"{_XOAI}element"):
            if bitstream.get("name") != "bitstream":
                continue
            info = {field.get("name"): field.text for field in bitstream.findall(f"{_XOAI}field")}
            sequence = info.get("sid") or ""
            size = info.get("size") or ""
            files.append(
                ThesisFile(
                    bundle=bundle_name,
                    sequence=int(sequence) if sequence.isdigit() else 0,
                    name=info.get("name") or "",
                    description=info.get("description"),
                    format=info.get("format"),
                    size=int(size) if size.isdigit() else 0,
                    url=info.get("url") or "",
                    md5=info.get("checksum") if info.get("checksumAlgorithm") == "MD5" else None,
                    access=info.get("drm"),
                )
            )
    return files


def _parse_timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.strip())
    # OAI gives times in UTC, and a date without a time when its granularity is a day.
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
