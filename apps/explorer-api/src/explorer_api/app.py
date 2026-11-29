"""The FastAPI application: the search endpoint and the one handler that turns errors into answers.

The application never loads a setup or a model. The program that starts it gives it
a function that returns the current `PlatformWrapper`, because the program will load the
setups again when an index manifest changes. Tests give it a platform with fake models.
"""

import json
import logging
from collections.abc import Callable
from importlib.metadata import version
from typing import Annotated, Literal

from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from explorer.domain import ConfigurationError, InvalidRequest, Language, NotFound, Unavailable
from explorer.search.platform import MAX_LIMIT, PlatformWrapper

_LOG = logging.getLogger(__name__)

DEFAULT_LIMIT = 20

# The codes of `Language`, which a test compares with it. With `Language` itself, FastAPI
# would put its docstring, written for programmers, into the specification.
UiLanguage = Literal["cs", "sk", "en"]


class ThesisHit(BaseModel):
    """One thesis of a result: its id, the version that the search found and its score."""

    thesis_id: str
    version: int
    score: float


class SearchResponse(BaseModel):
    """The theses of one search, best first, with the fingerprint of the setup."""

    # Identifies the setup and its index builds, so the result can be repeated.
    fingerprint: str
    theses: list[ThesisHit]


class ErrorResponse(BaseModel):
    """The body of every answer of the error handler."""

    detail: str


def create_app(current_platform: Callable[[], PlatformWrapper]) -> FastAPI:
    """Return the application, whose endpoint searches with `current_platform()`."""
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
        theses = [
            ThesisHit(thesis_id=thesis.thesis_id, version=thesis.version, score=thesis.score)
            for thesis in result.theses.candidates
        ]
        return SearchResponse(fingerprint=platform.setup.fingerprint, theses=theses)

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
    document = create_app(_no_search).openapi()
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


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
