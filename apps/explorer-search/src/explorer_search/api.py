"""The call of `GET /v1/search` of the explorer API, the only network call of the client.

The client reads from each thesis only the fields of `Hit`, under the names that the
specification of the API gives them.
"""

import json
from dataclasses import dataclass, fields
from typing import Any, cast

import httpx2

_TIMEOUT = httpx2.Timeout(60.0, connect=5.0)
# The API answers 503 when a service that the search needs is down, and a proxy in front of
# it 502 or 504 when the API does not answer, so a later run can succeed.
_PASSING = frozenset({502, 503, 504})


class QueryRefused(Exception):
    """The API refused the query or its parameters, with the reason that it gave."""


class ApiUnavailable(Exception):
    """The API did not answer, or answered that it cannot search now."""


class UnknownAnswer(Exception):
    """The API answered with a status or a body that the client does not read."""


@dataclass(frozen=True, slots=True)
class Hit:
    """One thesis of a result, with the fields that the client prints."""

    title: str
    authors: tuple[str, ...]
    year: int | None
    faculty: str | None
    thesis_type: str | None
    defence_status: str | None
    dspace_url: str


@dataclass(frozen=True, slots=True)
class Answer:
    """The body of an answer as the API sent it, and its theses, best first."""

    body: bytes
    hits: tuple[Hit, ...]


def search(
    api: str, query: str, limit: int, transport: httpx2.BaseTransport | None = None
) -> Answer:
    """Return the answer of the API at `api`, such as `http://localhost:8080`, to `query`.

    Raises:
        QueryRefused: The API answered 400 or 422.
        ApiUnavailable: The API did not answer, or answered 502, 503 or 504.
        UnknownAnswer: The API answered with another status, or with a body that cannot be
            decoded or lacks the fields of `Hit`.
    """
    with httpx2.Client(base_url=api, timeout=_TIMEOUT, transport=transport) as client:
        try:
            response = client.get("/v1/search", params={"q": query, "limit": limit})
        except httpx2.TransportError as error:
            raise ApiUnavailable(str(error) or type(error).__name__) from error
        except httpx2.RequestError as error:
            raise UnknownAnswer(str(error) or type(error).__name__) from error
    status = response.status_code
    if status in (400, 422):
        raise QueryRefused(_read_detail(response))
    if status in _PASSING:
        raise ApiUnavailable(f"HTTP {status}")
    if status != 200:
        raise UnknownAnswer(f"HTTP {status}")
    return Answer(response.content, _read_hits(response.content))


def _read_detail(response: httpx2.Response) -> str:
    # The API gives the reason in `detail`, FastAPI a list of errors for a wrong parameter.
    try:
        detail = json.loads(response.content).get("detail")
    except (ValueError, AttributeError, RecursionError):
        detail = None
    return detail if isinstance(detail, str) else f"HTTP {response.status_code}"


def _read_hits(body: bytes) -> tuple[Hit, ...]:
    try:
        return _read_theses(json.loads(body)["theses"])
    except (ValueError, KeyError, TypeError, RecursionError) as error:
        raise UnknownAnswer("the answer lacks a field of a thesis") from error


def _read_theses(theses: object) -> tuple[Hit, ...]:
    if not isinstance(theses, list):
        raise TypeError(theses)
    return tuple(_read_hit(thesis) for thesis in cast("list[object]", theses))


def _read_hit(thesis: object) -> Hit:
    if not isinstance(thesis, dict):
        raise TypeError(thesis)
    # The names of the fields come only from `Hit`, which a test compares with the API.
    values = {field.name: cast("dict[str, Any]", thesis)[field.name] for field in fields(Hit)}
    authors = values["authors"]
    if not isinstance(authors, list):
        raise TypeError(authors)
    names = cast("list[object]", authors)
    if not all(isinstance(name, str) for name in names):
        raise TypeError(names)
    values["authors"] = tuple(names)
    return Hit(**values)
