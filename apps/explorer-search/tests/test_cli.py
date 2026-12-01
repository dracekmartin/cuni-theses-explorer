import json
from collections.abc import Callable

import httpx2
import pytest
from typer.testing import CliRunner, Result

from explorer_search.cli import create_app

_API = "http://api.fake.test"

type Handler = Callable[[httpx2.Request], httpx2.Response]


def _thesis(number: int, **changes: object) -> dict[str, object]:
    thesis: dict[str, object] = {
        "thesis_id": f"fake-{number:04d}",
        "version": 1,
        "score": 1.0 - number / 10,
        "title": f"Práce {number}",
        "title_language": "cs",
        "authors": ["Testová, Alena"],
        "year": 2024,
        "faculty": "Fakulta zkušebních věd",
        "thesis_type": "diplomová práce",
        "defence_status": "O",
        "dspace_url": f"https://dspace.fake.test/handle/fake-{number:04d}",
    }
    return {**thesis, **changes}


def _answering(status: int, body: object) -> Handler:
    def handle(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(status, json=body)

    return handle


def _run(handler: Handler, *args: str) -> Result:
    app = create_app(httpx2.MockTransport(handler))
    return CliRunner().invoke(app, [*args, "--api", _API])


def test_theses_are_printed_with_rank_title_details_and_link() -> None:
    first = _thesis(1, authors=["Testová, Alena", "Zkušební, Karel"])
    second = _thesis(2, year=None, faculty=None, defence_status="N")
    result = _run(_answering(200, {"fingerprint": "fake", "theses": [first, second]}), "energie")
    assert result.exit_code == 0, result.output
    assert result.stdout == (
        "1. Práce 1\n"
        "   Testová, Alena; Zkušební, Karel · 2024 · Fakulta zkušebních věd"
        " · diplomová práce, defended\n"
        "   https://dspace.fake.test/handle/fake-0001\n"
        "2. Práce 2\n"
        "   Testová, Alena · diplomová práce, not defended\n"
        "   https://dspace.fake.test/handle/fake-0002\n"
    )


def test_thesis_without_title_and_details_prints_its_link() -> None:
    bare = _thesis(
        1, title="", authors=[], year=None, faculty=None, thesis_type=None, defence_status=None
    )
    result = _run(_answering(200, {"fingerprint": "fake", "theses": [bare]}), "energie")
    assert result.stdout == "1. (no title)\n   https://dspace.fake.test/handle/fake-0001\n"


def test_no_thesis_found_is_said() -> None:
    result = _run(_answering(200, {"fingerprint": "fake", "theses": []}), "energie")
    assert result.exit_code == 0
    assert result.stdout == "No thesis found.\n"


def test_request_carries_the_query_and_the_limit() -> None:
    requests: list[httpx2.Request] = []

    def recording(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json={"fingerprint": "fake", "theses": []})

    _run(recording, "sluneční energie", "--limit", "5")
    (request,) = requests
    assert request.url.path == "/v1/search"
    assert dict(request.url.params) == {"q": "sluneční energie", "limit": "5"}


def test_json_prints_the_answer_of_the_api_unchanged() -> None:
    # Compact, as FastAPI writes it, so that JSON written again would differ.
    answer = {"fingerprint": "fake", "theses": [_thesis(1)]}
    body = json.dumps(answer, ensure_ascii=False, separators=(",", ":")).encode()

    def answering(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=body, headers={"content-type": "application/json"})

    result = _run(answering, "energie", "--json")
    assert result.exit_code == 0
    assert result.stdout_bytes == body


@pytest.mark.parametrize("status", [400, 422])
def test_refused_query_ends_with_2_and_the_reason_of_the_api(status: int) -> None:
    result = _run(_answering(status, {"detail": "the query is empty"}), "   ")
    assert result.exit_code == 2
    assert "the query is empty" in result.stderr


def _refusing_connection(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError("fake connection refused", request=request)


def _timing_out(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ReadTimeout("fake timeout", request=request)


@pytest.mark.parametrize(
    "handler",
    [
        _answering(502, {"detail": "fake bad gateway"}),
        _answering(503, {"detail": "fake down"}),
        _answering(504, {"detail": "fake gateway timeout"}),
        _refusing_connection,
        _timing_out,
    ],
    ids=["502", "503", "504", "connection", "timeout"],
)
def test_api_that_does_not_answer_ends_with_75(handler: Handler) -> None:
    result = _run(handler, "energie")
    assert result.exit_code == 75
    assert f"The API at {_API} does not answer" in result.stderr


def _answering_bytes(body: bytes, **headers: str) -> Handler:
    def handle(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=body, headers=headers)

    return handle


@pytest.mark.parametrize(
    "handler",
    [
        _answering(500, {"detail": "internal error"}),
        _answering(200, {"theses": [{"x": 1}]}),
        _answering(200, {"theses": {}}),
        _answering(200, {"theses": [_thesis(1, authors="Testová, Alena")]}),
        _answering_bytes(b"not gzip", **{"content-encoding": "gzip"}),
        _answering_bytes(b"[" * 100_000),
    ],
    ids=["500", "missing-field", "theses-not-a-list", "authors-not-a-list", "gzip", "deep"],
)
def test_unknown_answer_ends_with_1(handler: Handler) -> None:
    result = _run(handler, "energie")
    assert result.exit_code == 1
    assert "answered in an unknown form" in result.stderr


@pytest.mark.parametrize(
    "address", ["localhost:8080", "http://", "http://127.0.0.1:99999", "ftp://api.fake.test"]
)
def test_wrong_address_ends_with_2_before_any_request(address: str) -> None:
    requests: list[httpx2.Request] = []

    def recording(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json={"theses": []})

    result = CliRunner().invoke(
        create_app(httpx2.MockTransport(recording)), ["energie", "--api", address]
    )
    assert result.exit_code == 2
    assert requests == []
