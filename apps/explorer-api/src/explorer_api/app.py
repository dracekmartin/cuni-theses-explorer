"""The FastAPI application: the search endpoint and the one handler that turns errors into answers.

The application never loads a setup or a model. The program that starts it gives it
a function that returns the current `PlatformWrapper`, because the program will load the
setups again when an index manifest changes. Tests give it a platform with fake models.
Every request gets an id and one line in the log, and a search writes its query to the log
of queries.
"""

import json
import logging
import secrets
import time
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping
from importlib.metadata import version
from typing import Annotated, Literal

from fastapi import FastAPI, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from explorer.catalog.cards import Card
from explorer.domain import (
    ConfigurationError,
    InvalidRequest,
    Language,
    NotFound,
    ThesisId,
    Unavailable,
)
from explorer.search.candidates import ScoredThesis
from explorer.search.platform import MAX_LIMIT, PlatformWrapper
from explorer_api.logs import QUERIES, REQUEST_ID

_LOG = logging.getLogger(__name__)
_REQUESTS = logging.getLogger("explorer_api.requests")

DEFAULT_LIMIT = 20

# The codes of `Language`, which a test compares with it. With `Language` itself, FastAPI
# would put its docstring, written for programmers, into the specification.
UiLanguage = Literal["cs", "sk", "en"]

type CardLookup = Callable[[Collection[ThesisId]], Mapping[ThesisId, Card]]
"""Returns the card of the current version of each thesis id it gets.

A thesis that the catalog does not know is missing from the result.
"""


class ThesisHit(BaseModel):
    """One thesis of a result with what the result shows of it.

    `thesis_id`, `version` and `score` come from the search, the fields from `title` to
    `defence_status` from the current version in the catalog.
    """

    thesis_id: str
    version: int
    score: float
    title: str = Field(description="Empty when DSpace gives no title.")
    title_language: str | None = Field(description="Such as `cs`, null when DSpace gives none.")
    authors: list[str]
    year: int | None
    faculty: str | None
    thesis_type: str | None = Field(description="Such as `diplomová práce`, as DSpace writes it.")
    defence_status: str | None = Field(
        description="The code that DSpace writes, such as `O` defended, `N` failed or"
        " `U` recognized, null when DSpace gives none."
    )
    dspace_url: str = Field(description="The page of the thesis in DSpace.")


class SearchResponse(BaseModel):
    """The theses of one search, best first, with the fingerprint of the setup."""

    # Identifies the setup and its index builds, so the result can be repeated.
    fingerprint: str
    theses: list[ThesisHit]


class ErrorResponse(BaseModel):
    """The body of every answer of the error handler."""

    detail: str


def create_app(
    current_platform: Callable[[], PlatformWrapper], find_cards: CardLookup, dspace_address: str
) -> FastAPI:
    """Return the application, whose endpoint searches with `current_platform()`.

    Args:
        current_platform: Returns the platform wrapper of the current setup.
        find_cards: Reads the cards of the theses that a search found.
        dspace_address: The address of DSpace without a trailing slash, such as
            `https://dspace.cuni.cz`, from which each thesis gets the link to its page.
    """
    app = FastAPI(title="Theses explorer", version=version("explorer-api"))

    @app.get(
        "/v1/search",
        # The types generated for the web UI name the operation after it, instead of
        # `search_v1_search_get`.
        operation_id="search",
        responses={
            400: {"model": ErrorResponse, "description": "The query is empty or too long."},
            503: {"model": ErrorResponse, "description": "A service of the search is down."},
        },
    )
    def search(
        q: Annotated[str, Query(description="The text that the user typed.")],
        lang: Annotated[
            UiLanguage | None, Query(description="The language of the user interface.")
        ] = None,
        limit: Annotated[
            int, Query(ge=1, le=MAX_LIMIT, description="The most theses to return.")
        ] = DEFAULT_LIMIT,
    ) -> SearchResponse:
        """Find the theses that DSpace publishes now for a query, best first."""
        platform = current_platform()
        result = platform.search(q, None if lang is None else Language(lang), limit)
        # Only a query that the search ran, so a refused one of any length never reaches the
        # log. repr escapes line breaks, so a query cannot write a line of its own.
        QUERIES.info("setup %s: %r", platform.setup.name, q)
        found = result.theses.candidates
        cards = find_cards([thesis.thesis_id for thesis in found])
        # The visibility guard keeps only theses that the catalog knows, and the catalog
        # deletes no thesis, so a missing card is a fault and answers 500.
        theses = [_hit(thesis, cards[thesis.thesis_id], dspace_address) for thesis in found]
        return SearchResponse(fingerprint=platform.setup.fingerprint, theses=theses)

    @app.middleware("http")
    async def log_request(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        """Give the request an id for the log, and log one line once the application answers."""
        # Never reset: the server logs the traceback of a 500 after this function, and the id
        # has to be there. Each request runs in a task of its own, so the id ends with it.
        REQUEST_ID.set(secrets.token_hex(8))
        started = time.perf_counter()
        # Stays 500 when the application raises instead of answering.
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            template = _route_template(app.routes, request.scope.get("endpoint"))
            seconds = time.perf_counter() - started
            _REQUESTS.info("%s %s %d %.0f ms", request.method, template, status, seconds * 1000)

    # An error of the core gets its answer here and goes no further, so a 4xx never reaches
    # the log of the server as a failure.
    for kind in (InvalidRequest, NotFound, Unavailable, ConfigurationError):
        app.add_exception_handler(kind, _answer_error)
    # Any other exception gets a 500 here, and Starlette then passes it on to the server,
    # which logs it with its traceback.
    app.add_exception_handler(Exception, _answer_error)
    return app


def specification() -> str:
    """Return the OpenAPI specification of the application as JSON indented by two spaces."""
    document = create_app(_no_search, _no_cards, "https://dspace.cuni.cz").openapi()
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


def _hit(thesis: ScoredThesis, card: Card, dspace_address: str) -> ThesisHit:
    return ThesisHit(
        thesis_id=thesis.thesis_id,
        version=thesis.version,
        score=thesis.score,
        title=card.title,
        title_language=card.title_language,
        authors=list(card.authors),
        year=card.year,
        faculty=card.faculty,
        thesis_type=card.thesis_type,
        defence_status=card.defence_status,
        # The page that `DspaceClient.page_exists` checks in the harvest.
        dspace_url=f"{dspace_address}/handle/{thesis.thesis_id}",
    )


def _route_template(routes: Iterable[object], endpoint: object) -> str:
    # The route as it is defined, never the path that the client sent, which can carry any
    # text: a mistyped path, or later an id in a parameter of the path. Starlette names the
    # matched route only by its endpoint, also for the routes that FastAPI adds itself.
    if endpoint is None:
        return "unmatched"
    for route in routes:
        if getattr(route, "endpoint", None) is endpoint:
            path: object = getattr(route, "path", None)
            return path if isinstance(path, str) else "unmatched"
    return "unmatched"


def _answer_error(_request: Request, error: Exception) -> JSONResponse:
    status, detail = _status_and_detail(error)
    return JSONResponse({"detail": detail}, status_code=status)


def _status_and_detail(error: Exception) -> tuple[int, str]:
    match error:
        case InvalidRequest():
            return 400, str(error)
        case NotFound():
            return 404, str(error)
        # The message of a failure on our side can name a host or a file, so it goes only
        # to the log, and the client learns only that the search is down.
        case Unavailable():
            _LOG.error("a service of the search is unavailable", exc_info=error)
            return 503, "a service that the search needs does not answer, try again later"
        case ConfigurationError():
            _LOG.error("configuration error while the API runs", exc_info=error)
            return 503, "the search is not available now"
        case _:
            return 500, "internal error"


def _no_search() -> PlatformWrapper:
    # The specification needs only the routes, and nothing searches with this application.
    raise TypeError("the application for the specification cannot search")


def _no_cards(_thesis_ids: Collection[ThesisId]) -> Mapping[ThesisId, Card]:
    raise TypeError("the application for the specification reads no cards")
