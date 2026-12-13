"""A fake DSpace for tests: OAI-PMH in the xoai format, the pages of theses and their files.

It answers through `httpx2.MockTransport`, or over a socket of its own for a program that
runs in another process. Its theses are synthetic and built in code. It keeps the quirks
of DSpace UK that synchronization relies on: pages joined by resumption tokens, deleted
records, a removed thesis whose record stays listed while its page answers 404, a stale
second record with a space after the handle, and a change of access that leaves the
datestamp alone.
"""

import hashlib
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

import httpx2

from explorer.harvest.dspace import DspaceConfig

THESIS_COLLECTION = "col_fake_theses"
OLD_THESIS_COLLECTION = "col_fake_theses_before_2006"
OTHER_COLLECTION = "col_fake_journals"
START = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)

_OAI = "http://www.openarchives.org/OAI/2.0/"
_XOAI = "http://www.lyncode.com/xoai"
_SETS = {
    THESIS_COLLECTION: "Kvalifikační práce",
    OLD_THESIS_COLLECTION: "Kvalifikační práce obhajované před rokem 2006",
    OTHER_COLLECTION: "Časopisy",
}
_LANGUAGES = {"cs": "cs_CZ", "sk": "sk_SK", "en": "en_US"}
_RESTRICTED = "restricted access"


@dataclass(frozen=True, slots=True)
class FakeThesis:
    """A synthetic thesis as the fake DSpace serves it."""

    thesis_id: str
    title: str
    datestamp: datetime
    authors: tuple[str, ...] = ("Testová, Alena",)
    supervisors: tuple[str, ...] = ("Zkušební, Bohumil",)
    year: int = 2024
    faculty: str = "Fakulta zkušebních věd"
    thesis_type: str = "diplomová práce"
    defence_status: str | None = "O"
    language: str = "cs"
    abstract: str | None = None
    body: str | None = None
    collection: str = THESIS_COLLECTION
    drm: str | None = None
    availability: str = "V"
    embargo_reason: str | None = None
    deleted: bool = False
    page_gone: bool = False
    stale_duplicate: bool = False


def fake_thesis(number: int) -> FakeThesis:
    """Return a synthetic thesis `fake-NNNN` with a short Czech text.

    `dataclasses.replace` changes its fields, such as `replace(fake_thesis(1), body=None)`.
    """
    return FakeThesis(
        thesis_id=f"fake-{number:04d}",
        title=f"Syntetická práce číslo {number}",
        datestamp=START - timedelta(days=30) + timedelta(minutes=number),
        abstract=f"Abstrakt syntetické práce číslo {number}.",
        body=f"Text syntetické práce číslo {number}. Druhá věta textu.",
    )


class FakeDspace:
    """Answers HTTP requests as DSpace UK does, for the theses it holds.

    `now` is the time it reports, and tests move it forward. `on_request` sees every request
    before the answer, so a test can stop a run after a number of requests.
    """

    def __init__(
        self, theses: Iterable[FakeThesis] = (), *, page_size: int = 2, now: datetime = START
    ) -> None:
        self.url = "https://dspace.fake.test"
        self.page_size = page_size
        self.now = now
        self.requests: list[httpx2.Request] = []
        self.on_request: Callable[[httpx2.Request], None] | None = None
        self._theses = {thesis.thesis_id: thesis for thesis in theses}
        self._removed: set[str] = set()
        self._page_status: dict[str, int] = {}
        self._lock = threading.Lock()

    def thesis(self, thesis_id: str) -> FakeThesis:
        """Return a thesis that the fake DSpace holds."""
        return self._theses[thesis_id]

    def add(self, thesis: FakeThesis) -> None:
        """Publish a new thesis, or replace one with the same id."""
        self._theses[thesis.thesis_id] = thesis

    def correct(self, thesis: FakeThesis) -> None:
        """Replace the metadata or the text of a thesis, which moves its datestamp to now."""
        self._theses[thesis.thesis_id] = replace(thesis, datestamp=self.now)

    def lock_text(self, thesis_id: str, *, touch: bool = False) -> None:
        """Lock the text of a thesis for members of the university only.

        As in DSpace UK the datestamp stays, so only a full harvest sees the change, unless
        `touch` moves it to now.
        """
        thesis = replace(
            self._theses[thesis_id],
            drm=_RESTRICTED,
            availability="VUK",
            embargo_reason="Dokument je přístupný jen členům univerzity.",
        )
        self._theses[thesis_id] = replace(thesis, datestamp=self.now) if touch else thesis

    def withdraw(self, thesis_id: str) -> None:
        """Remove a thesis the way DSpace UK does: the record stays listed, the page answers 404."""
        self._theses[thesis_id] = replace(self._theses[thesis_id], page_gone=True)

    def delete(self, thesis_id: str) -> None:
        """Keep only a deleted header of a thesis in OAI, with the datestamp of now."""
        self._theses[thesis_id] = replace(
            self._theses[thesis_id], deleted=True, page_gone=True, datestamp=self.now
        )

    def remove(self, thesis_id: str) -> None:
        """Drop a thesis from OAI and from the pages without a trace."""
        self._removed.add(thesis_id)

    def answer_page(self, thesis_id: str, status: int) -> None:
        """Let the page of a thesis answer with an HTTP status, such as 403 or 500."""
        self._page_status[thesis_id] = status

    def config(self, **changes: object) -> DspaceConfig:
        """Return the configuration of DSpace that points at this fake, without waits."""
        settings: dict[str, object] = {
            "url": self.url,
            "requests_per_second": 100,
            "first_wait_seconds": 0,
            "max_wait_seconds": 0,
        }
        settings.update(changes)
        return DspaceConfig.model_validate(settings)

    def transport(self) -> httpx2.MockTransport:
        """Return a transport that hands every request of a client to this fake."""
        return httpx2.MockTransport(self.handle)

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        """Return the answer of DSpace to one request."""
        with self._lock:
            self.requests.append(request)
        if self.on_request is not None:
            self.on_request(request)
        path = unquote(request.url.path)
        if path == "/oai/request":
            return _xml(self._oai(dict(request.url.params)))
        if path.startswith("/handle/"):
            thesis_id = path.removeprefix("/handle/")
            if thesis_id in self._page_status:
                return httpx2.Response(self._page_status[thesis_id], text="<html>Chyba</html>")
            thesis = self._visible(thesis_id)
            if thesis is None or thesis.page_gone:
                return httpx2.Response(404, text="<html>Stránka nenalezena</html>")
            return httpx2.Response(200, text="<html>Stránka práce</html>")
        if path.startswith("/bitstream/handle/"):
            address = path.removeprefix("/bitstream/handle/")
            return self._file(address, request.url.params.get("sequence"))
        if path.startswith("/bitstream/"):
            # DSpace UK sends the address of a file in OAI, <handle>/<sequence>/<name>, on to
            # handle/<handle>/<name>?sequence=<sequence>.
            parts = path.removeprefix("/bitstream/").rsplit("/", 2)
            if len(parts) != 3:
                return httpx2.Response(404)
            handle, sequence, name = parts
            target = f"/bitstream/handle/{handle}/{name}?sequence={sequence}"
            return httpx2.Response(301, headers={"Location": target})
        if path == "/login":
            page = "<html>Přihlášení</html>".encode()
            return httpx2.Response(200, content=page, headers={"Content-Type": "text/html"})
        return httpx2.Response(404)

    def _visible(self, thesis_id: str) -> FakeThesis | None:
        if thesis_id in self._removed:
            return None
        return self._theses.get(thesis_id)

    def _listed(self) -> list[tuple[str, FakeThesis]]:
        listed: list[tuple[str, FakeThesis]] = []
        for thesis_id in sorted(self._theses.keys() - self._removed):
            thesis = self._theses[thesis_id]
            # Listed first and with the same datestamp, the harder case for a harvester.
            if thesis.stale_duplicate and not thesis.deleted:
                listed.append((thesis_id + " ", replace(thesis, title=thesis.title + " (stará)")))
            listed.append((thesis_id, thesis))
        return listed

    def _oai(self, params: dict[str, str]) -> ET.Element:
        root = _root(self.now, params)
        verb = params.get("verb")
        if verb == "Identify":
            identify = _sub(root, "Identify")
            _sub(identify, "repositoryName", "Fake DSpace")
            _sub(identify, "granularity", "YYYY-MM-DDThh:mm:ssZ")
            return root
        if verb == "ListSets":
            return self._list_sets(root, params)
        if verb == "ListRecords":
            return self._list_records(root, params)
        return _error(root, "badVerb")

    def _list_sets(self, root: ET.Element, params: dict[str, str]) -> ET.Element:
        token = params.get("resumptionToken")
        offset = int(token.removeprefix("sets/")) if token else 0
        specs = list(_SETS)
        page = specs[offset : offset + self.page_size]
        body = _sub(root, "ListSets")
        for spec in page:
            item = _sub(body, "set")
            _sub(item, "setSpec", spec)
            _sub(item, "setName", _SETS[spec])
        following = offset + self.page_size
        _token(body, f"sets/{following}" if following < len(specs) else None, len(specs), offset)
        return root

    def _list_records(self, root: ET.Element, params: dict[str, str]) -> ET.Element:
        token = params.get("resumptionToken")
        if token is not None:
            parts = token.split("/")
            if len(parts) != 5 or parts[0] != "xoai" or not parts[4].isdigit():
                return _error(root, "badResumptionToken")
            since, until, spec, offset = parts[1] or None, parts[2], parts[3], int(parts[4])
        else:
            if params.get("metadataPrefix") != "xoai":
                return _error(root, "cannotDisseminateFormat")
            since, until = params.get("from"), params.get("until", "")
            spec, offset = params.get("set", ""), 0
        low = _parse_time(since) if since else None
        high = _parse_time(until) if until else None
        matching = [
            (identifier, thesis)
            for identifier, thesis in self._listed()
            if thesis.collection == spec
            and (low is None or _second(thesis.datestamp) >= low)
            and (high is None or _second(thesis.datestamp) <= high)
        ]
        if not matching:
            return _error(root, "noRecordsMatch")
        body = _sub(root, "ListRecords")
        for identifier, thesis in matching[offset : offset + self.page_size]:
            self._record(body, identifier, thesis)
        following = offset + self.page_size
        more = f"xoai/{since or ''}/{until}/{spec}/{following}"
        if following < len(matching) or offset > 0:
            _token(body, more if following < len(matching) else None, len(matching), offset)
        return root

    def _record(self, body: ET.Element, identifier: str, thesis: FakeThesis) -> None:
        record = _sub(body, "record")
        header = _sub(record, "header")
        if thesis.deleted:
            header.set("status", "deleted")
        _sub(header, "identifier", f"oai:https://dspace.fake.test:{identifier}")
        _sub(header, "datestamp", _oai_time(thesis.datestamp))
        _sub(header, "setSpec", "com_fake_university")
        _sub(header, "setSpec", thesis.collection)
        if thesis.deleted:
            return
        metadata = ET.SubElement(_sub(record, "metadata"), f"{{{_XOAI}}}metadata")
        for key, language, value in _fields(thesis):
            _add_field(metadata, key, language, value)
        self._bundles(metadata, identifier, thesis)
        others = _xoai(metadata, "others")
        _xoai_field(others, "handle", identifier)
        _xoai_field(others, "lastModifyDate", thesis.datestamp.strftime("%Y-%m-%d %H:%M:%S.000"))
        if thesis.drm is not None:
            _xoai_field(others, "drm", thesis.drm)
        repository = _xoai(metadata, "repository")
        _xoai_field(repository, "name", "Fake DSpace")

    def _bundles(self, metadata: ET.Element, identifier: str, thesis: FakeThesis) -> None:
        bundles = _xoai(metadata, "bundles")
        pdf = f"{thesis.thesis_id}.pdf"
        bitstreams = _bundle(bundles, "ORIGINAL")
        _bitstream(
            bitstreams,
            self.url,
            identifier,
            1,
            pdf,
            "Text práce",
            "application/pdf",
            b"%PDF-fake",
            thesis.drm,
        )
        if thesis.body is not None:
            content = thesis.body.encode("utf-8")
            text_files = _bundle(bundles, "TEXT")
            _bitstream(
                text_files,
                self.url,
                identifier,
                2,
                pdf + ".txt",
                "Extracted text",
                "text/plain",
                content,
                thesis.drm,
            )
        thumbnails = _bundle(bundles, "THUMBNAIL")
        _bitstream(
            thumbnails, self.url, identifier, 3, pdf + ".jpg", "Náhled", "image/jpeg", b"fake", None
        )

    def _file(self, address: str, sequence: str | None) -> httpx2.Response:
        # The address is <handle>/<name>, and a handle has no slash in the fake. Only the text
        # file, the file with the sequence number 2, has an answer.
        thesis_id, _, name = address.partition("/")
        thesis = self._visible(thesis_id)
        text = sequence == "2" and name.endswith(".txt")
        if thesis is None or thesis.page_gone or not text or thesis.body is None:
            return httpx2.Response(404)
        # DSpace answers a locked file with a redirect to its login page, not with an error.
        if thesis.drm == _RESTRICTED:
            return httpx2.Response(302, headers={"Location": "/login"})
        return httpx2.Response(
            200,
            content=thesis.body.encode("utf-8"),
            headers={"Content-Type": "text/plain;charset=ISO-8859-1"},
        )


@contextmanager
def serve(fake: FakeDspace, *, delay: float = 0) -> Generator[str]:
    """Serve a fake DSpace on a free port of 127.0.0.1 and yield its address.

    The fake takes the address as its `url`, so the links in its records point at the
    server. `delay` holds every answer back, so that a test catches a program mid-run.
    """

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            request = httpx2.Request("GET", fake.url + self.path)
            response = fake.handle(request)
            time.sleep(delay)
            content = response.read()
            self.send_response(response.status_code)
            for name, value in response.headers.items():
                if name.lower() not in ("content-length", "transfer-encoding"):
                    self.send_header(name, value)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.daemon_threads = True
    fake.url = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield fake.url
    finally:
        server.shutdown()
        server.server_close()


def _fields(thesis: FakeThesis) -> list[tuple[str, str | None, str]]:
    language = _LANGUAGES.get(thesis.language, "cs_CZ")
    fields: list[tuple[str, str | None, str]] = [
        ("dc.title", language, thesis.title),
        ("dc.date.issued", None, str(thesis.year)),
        ("dc.language.iso", None, f"{thesis.language}_{thesis.language.upper()}"),
        ("dc.type", "cs_CZ", thesis.thesis_type),
        ("dc.description.faculty", "cs_CZ", thesis.faculty),
        ("uk.faculty-name.cs", "cs_CZ", thesis.faculty),
        ("uk.file-availability", None, thesis.availability),
    ]
    fields.extend(("dc.creator", None, author) for author in thesis.authors)
    fields.extend(("dc.contributor.advisor", None, name) for name in thesis.supervisors)
    if thesis.abstract is not None:
        fields.append(("dc.description.abstract", language, thesis.abstract))
    if thesis.defence_status is not None:
        fields.append(("uk.thesis.defenceStatus", None, thesis.defence_status))
    if thesis.embargo_reason is not None:
        fields.append(("uk.embargo.reason", "cs_CZ", thesis.embargo_reason))
    return fields


def _add_field(metadata: ET.Element, key: str, language: str | None, value: str) -> None:
    element = metadata
    for name in [*key.split("."), language or "none"]:
        found = next((child for child in element if child.get("name") == name), None)
        element = found if found is not None else _xoai(element, name)
    _xoai_field(element, "value", value)


def _bundle(bundles: ET.Element, name: str) -> ET.Element:
    bundle = _xoai(bundles, "bundle")
    _xoai_field(bundle, "name", name)
    return _xoai(bundle, "bitstreams")


def _bitstream(
    bitstreams: ET.Element,
    url: str,
    identifier: str,
    sequence: int,
    name: str,
    description: str,
    file_format: str,
    content: bytes,
    drm: str | None,
) -> None:
    bitstream = _xoai(bitstreams, "bitstream")
    _xoai_field(bitstream, "name", name)
    _xoai_field(bitstream, "originalName", name)
    _xoai_field(bitstream, "description", description)
    _xoai_field(bitstream, "format", file_format)
    _xoai_field(bitstream, "size", str(len(content)))
    _xoai_field(bitstream, "url", f"{url}/bitstream/{identifier}/{sequence}/{name}")
    _xoai_field(bitstream, "checksum", hashlib.md5(content, usedforsecurity=False).hexdigest())
    _xoai_field(bitstream, "checksumAlgorithm", "MD5")
    _xoai_field(bitstream, "sid", str(sequence))
    if drm is not None:
        _xoai_field(bitstream, "drm", drm)


def _root(now: datetime, params: dict[str, str]) -> ET.Element:
    root = ET.Element(f"{{{_OAI}}}OAI-PMH")
    _sub(root, "responseDate", _oai_time(now))
    request = _sub(root, "request", "https://dspace.fake.test/oai/request")
    for name, value in params.items():
        request.set(name, value)
    return root


def _error(root: ET.Element, code: str) -> ET.Element:
    _sub(root, "error", code).set("code", code)
    return root


def _token(body: ET.Element, token: str | None, size: int, offset: int) -> None:
    element = _sub(body, "resumptionToken", token)
    element.set("completeListSize", str(size))
    element.set("cursor", str(offset))


def _sub(parent: ET.Element, name: str, text: str | None = None) -> ET.Element:
    element = ET.SubElement(parent, f"{{{_OAI}}}{name}")
    element.text = text
    return element


def _xoai(parent: ET.Element, name: str) -> ET.Element:
    return ET.SubElement(parent, f"{{{_XOAI}}}element", name=name)


def _xoai_field(parent: ET.Element, name: str, value: str) -> None:
    ET.SubElement(parent, f"{{{_XOAI}}}field", name=name).text = value


def _xml(root: ET.Element) -> httpx2.Response:
    content = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    return httpx2.Response(200, content=content, headers={"Content-Type": "text/xml"})


def _oai_time(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed


def _second(moment: datetime) -> datetime:
    return moment.replace(microsecond=0)
