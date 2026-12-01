import logging
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import replace
from typing import override

import pytest
from fastapi.testclient import TestClient
from starlette.types import Receive, Scope, Send

from explorer.deployment import LoggingConfig
from explorer.domain import ThesisAccess, ThesisId
from explorer.search.platform import PlatformWrapper
from explorer.search.visibility import AccessLookup
from explorer.testing.fake_access import FakeAccess
from explorer.testing.fake_cards import FakeCards, fake_card
from explorer.testing.fake_index import FakeChunk
from explorer_api.app import create_app
from explorer_api.logs import QUERIES, REQUEST_ID, RequestIdFilter, configure_logging

# Stands for content that never belongs in the general log: a thesis or a query.
_MARKER = "fakemarkerqx"

type ClientFactory = Callable[[PlatformWrapper], TestClient]
type PlatformFactory = Callable[[Sequence[FakeChunk], AccessLookup], PlatformWrapper]


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    @override
    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _general_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    # The test client logs each of its requests with the URL, which a server never does.
    # pytest captures `explorer.queries` too, although the logger passes nothing on.
    return [
        record
        for record in caplog.records
        if not record.name.startswith("httpx") and record.name != QUERIES.name
    ]


@pytest.fixture
def general(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    caplog.set_level(logging.INFO)
    request_ids = RequestIdFilter()
    # pytest keeps the handler for the next tests, so the filter is removed after this one.
    caplog.handler.addFilter(request_ids)
    yield caplog
    caplog.handler.removeFilter(request_ids)


@pytest.fixture
def queries() -> Iterator[_Records]:
    handler = _Records()
    QUERIES.addHandler(handler)
    level = QUERIES.level
    QUERIES.setLevel(logging.INFO)
    yield handler
    QUERIES.removeHandler(handler)
    QUERIES.setLevel(level)


def _request_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == "explorer_api.requests"]


def _general_text(caplog: pytest.LogCaptureFixture) -> str:
    records = _general_records(caplog)
    return "\n".join(f"{record.getMessage()} {record.exc_text or ''}" for record in records)


def test_request_line_names_the_route_and_the_status(
    client: TestClient, general: pytest.LogCaptureFixture
) -> None:
    client.get("/v1/search", params={"q": f"energie {_MARKER}"})
    (line,) = _request_lines(general)
    assert line.startswith("GET /v1/search 200 ")
    assert line.endswith(" ms")
    assert _MARKER not in line


def test_unmatched_path_is_logged_as_a_fixed_word(
    client: TestClient, general: pytest.LogCaptureFixture
) -> None:
    assert client.get(f"/v1/{_MARKER}").status_code == 404
    (line,) = _request_lines(general)
    assert line.startswith("GET unmatched 404 ")


def test_route_that_fastapi_adds_is_logged_with_its_path(
    client: TestClient, general: pytest.LogCaptureFixture
) -> None:
    assert client.get("/openapi.json").status_code == 200
    (line,) = _request_lines(general)
    assert line.startswith("GET /openapi.json 200 ")


def test_request_that_raises_is_logged_with_500(
    client_with: ClientFactory, platform: PlatformWrapper, general: pytest.LogCaptureFixture
) -> None:
    def broken(_ids: Collection[ThesisId]) -> dict[ThesisId, ThesisAccess]:
        raise ValueError("fake impossible state")

    client = client_with(PlatformWrapper(platform.setup, broken))
    client.get("/v1/search", params={"q": "energie"})
    (line,) = _request_lines(general)
    assert line.startswith("GET /v1/search 500 ")


def test_records_of_one_request_carry_its_id(
    client_with: ClientFactory,
    platform: PlatformWrapper,
    access: FakeAccess,
    general: pytest.LogCaptureFixture,
) -> None:
    def logging_lookup(ids: Collection[ThesisId]) -> Mapping[ThesisId, ThesisAccess]:
        # Runs in the thread of the route, as the lookup of the catalog will.
        logging.getLogger("explorer.fake").info("looked up %d theses", len(ids))
        return access(ids)

    client = client_with(PlatformWrapper(platform.setup, logging_lookup))
    client.get("/v1/search", params={"q": "energie"})
    client.get("/v1/search", params={"q": "energie"})
    ids = [(r.name, getattr(r, "request_id", None)) for r in _general_records(general)]
    first, second = ids[:2], ids[2:]
    assert [name for name, _ in first] == ["explorer.fake", "explorer_api.requests"]
    assert len({request_id for _, request_id in first}) == 1
    assert first[0][1] not in {None, "-", second[0][1]}


def test_server_gets_the_request_id_with_an_exception(
    platform: PlatformWrapper, cards: FakeCards, dspace_address: str
) -> None:
    def broken(_ids: Collection[ThesisId]) -> dict[ThesisId, ThesisAccess]:
        raise ValueError("fake impossible state")

    app = create_app(lambda: PlatformWrapper(platform.setup, broken), cards, dspace_address)
    seen: list[str | None] = []

    # Stands in for uvicorn, which logs the traceback of a 500 after the application.
    async def server(scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await app(scope, receive, send)
        except ValueError:
            seen.append(REQUEST_ID.get())

    with TestClient(server) as client:
        assert client.get("/v1/search", params={"q": "energie"}).status_code == 500
    assert seen[0] not in {None, "-"}


def test_query_and_thesis_text_never_reach_the_general_log(
    client_with: ClientFactory,
    platform_over: PlatformFactory,
    cards: FakeCards,
    general: pytest.LogCaptureFixture,
    queries: _Records,
) -> None:
    chunks = [FakeChunk(1, "fake-0001", f"Ukládání energie do baterií {_MARKER}.")]
    card = replace(fake_card("fake-0001"), title=f"Název {_MARKER}", authors=(_MARKER,))
    cards.set("fake-0001", card)
    client = client_with(platform_over(chunks, FakeAccess("fake-0001")))
    found = client.get("/v1/search", params={"q": f"energie {_MARKER}"})
    refused = client.get("/v1/search", params={"q": _MARKER, "limit": _MARKER})
    too_long = client.get("/v1/search", params={"q": _MARKER * 100})
    assert [found.status_code, refused.status_code, too_long.status_code] == [200, 422, 400]
    assert _MARKER not in _general_text(general)
    # Only the query that the search ran, the refused ones never reach any log.
    assert [record.getMessage() for record in queries.records] == [
        f"setup bge-m3-dense: 'energie {_MARKER}'"
    ]


def test_query_log_passes_nothing_to_the_general_log() -> None:
    assert QUERIES.propagate is False


@pytest.fixture
def clean_logging() -> Iterator[None]:
    root = logging.getLogger()
    saved = (root.handlers[:], root.level, QUERIES.handlers[:], QUERIES.level)
    yield
    root.handlers[:], QUERIES.handlers[:] = saved[0], saved[2]
    root.setLevel(saved[1])
    QUERIES.setLevel(saved[3])


@pytest.mark.usefixtures("clean_logging")
def test_configured_logs_write_the_request_id_and_the_query_apart(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(LoggingConfig(level="INFO"))
    token = REQUEST_ID.set("fake-request")
    try:
        logging.getLogger("explorer_api.requests").info("GET /v1/search 200 1 ms")
        QUERIES.info("setup fake: %r", "energie\nINFO forged line")
    finally:
        REQUEST_ID.reset(token)
    lines = capsys.readouterr().err.splitlines()
    assert lines[0].endswith("INFO explorer_api.requests [fake-request]: GET /v1/search 200 1 ms")
    assert lines[1].endswith(r"query setup fake: 'energie\nINFO forged line'")
    assert "fake-request" not in lines[1]
    # A query that reached the general log too would make a third line.
    assert len(lines) == 2
