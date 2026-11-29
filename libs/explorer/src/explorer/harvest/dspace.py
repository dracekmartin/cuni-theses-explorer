"""The client of DSpace: OAI-PMH, the pages of theses and their files.

This is the boundary module for HTTP calls to DSpace, and the only place that retries them.
"""

import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from types import TracebackType
from typing import Self
from urllib.parse import urljoin, urlsplit

import httpx2
from pydantic import Field, model_validator

from explorer.config import ConfigModel
from explorer.domain import ConfigurationError, RecordPage, ThesisId, Unavailable
from explorer.harvest.xoai import BrokenResponse, OaiResponse, parse_response

_logger = logging.getLogger(__name__)
_USER_AGENT = "cuni-theses-explorer (+https://github.com/dracekmartin/cuni-theses-explorer)"
_PASSING_STATUS = (429, 502, 503, 504)
# DSpace UK sends a file on once, and a locked one a second time, to the login page.
_MAX_REDIRECTS = 5


class DspaceConfig(ConfigModel):
    """Where DSpace is, which of its collections hold theses, and the limits of reading it."""

    url: str = Field(default="https://dspace.cuni.cz", pattern=r"^https?://\S+[^/]$")
    thesis_collections: tuple[str, ...] = Field(
        default=("Kvalifikační práce", "Kvalifikační práce obhajované před rokem 2006"),
        min_length=1,
    )
    requests_per_second: float = Field(default=3, gt=0, le=100)
    connect_timeout_seconds: float = Field(default=30, gt=0)
    read_timeout_seconds: float = Field(default=60, gt=0)
    attempts: int = Field(default=5, ge=1, le=20)
    first_wait_seconds: float = Field(default=1, ge=0)
    max_wait_seconds: float = Field(default=60, ge=0)

    @model_validator(mode="after")
    def _first_wait_within_the_cap(self) -> Self:
        # Otherwise the first retry would already exceed the cap and never happen.
        if self.first_wait_seconds > self.max_wait_seconds:
            raise ValueError("first_wait_seconds must not exceed max_wait_seconds")
        return self


def _sleep(seconds: float) -> bool:
    time.sleep(seconds)
    return False


class DspaceClient:
    """Reads DSpace one request at a time, within the rate of its configuration.

    After a refused or broken connection, a timeout, HTTP 429, 502, 503 or 504, or a cut-off
    body, the client asks again after a growing wait, and `Retry-After` sets the wait up to
    its cap. A request that fails every attempt raises Unavailable. `wait` waits between the
    attempts and returns True when the program asks to stop, as `threading.Event.wait` does.
    """

    def __init__(
        self,
        config: DspaceConfig,
        transport: httpx2.BaseTransport | None = None,
        wait: Callable[[float], bool] = _sleep,
    ) -> None:
        self._config = config
        self._wait = wait
        self._next_start = 0.0
        self._restarted: set[str] = set()
        self._client = httpx2.Client(
            transport=transport,
            timeout=httpx2.Timeout(
                config.read_timeout_seconds, connect=config.connect_timeout_seconds
            ),
            headers={"User-Agent": _USER_AGENT},
            follow_redirects=False,
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Close the connections to DSpace."""
        self._client.close()

    def server_time(self) -> datetime:
        """Return the time of DSpace, where the next harvest of changes starts."""
        return self._oai({"verb": "Identify"}).response_date

    def thesis_sets(self) -> tuple[str, ...]:
        """Return the sets of the collections named in the configuration.

        A name that no collection has raises ConfigurationError, because a full harvest
        would otherwise withdraw the theses of a renamed collection.
        """
        found: list[tuple[str, str]] = []
        params: dict[str, str] = {"verb": "ListSets"}
        while True:
            response = self._oai(params)
            found.extend(
                (spec, name)
                for spec, name in response.sets
                if spec.startswith("col_") and name in self._config.thesis_collections
            )
            if response.token is None:
                break
            params = {"verb": "ListSets", "resumptionToken": response.token}
        if missing := set(self._config.thesis_collections) - {name for _, name in found}:
            raise ConfigurationError(f"DSpace has no collection named {', '.join(sorted(missing))}")
        return tuple(spec for spec, _ in found)

    def records(self, set_spec: str, since: datetime | None, token: str | None) -> RecordPage:
        """Return the next page of records of a set changed since a time, or of all records.

        The request has no upper bound of time. A record that changes during a harvest then
        stays in the list, and the offset that the token holds does not move.
        """
        if token is not None:
            params = {"verb": "ListRecords", "resumptionToken": token}
        else:
            params = {"verb": "ListRecords", "metadataPrefix": "xoai", "set": set_spec}
            if since is not None:
                params["from"] = _oai_time(since)
        response = self._oai(params)
        if response.error == "badResumptionToken" and token is not None:
            # A token that DSpace keeps refusing would read the first page forever.
            if set_spec in self._restarted:
                raise Unavailable(f"DSpace refused the tokens of set {set_spec} twice")
            self._restarted.add(set_spec)
            # Saving a record twice changes nothing, so the set may start again.
            _logger.warning("DSpace refused the token of set %s, reading the set again", set_spec)
            return self.records(set_spec, since, None)
        if response.error == "noRecordsMatch":
            return RecordPage((), None)
        if response.error is not None:
            raise ValueError(f"OAI-PMH answered with the error {response.error}")
        if response.stale:
            _logger.info("left out %d stale records of set %s", response.stale, set_spec)
        return RecordPage(response.records, response.token, response.size)

    def page_exists(self, thesis_id: ThesisId) -> bool | None:
        """Return whether DSpace shows the page of a thesis, or None when its answer says neither.

        A removed thesis answers 404 or 410, a thesis that is not public 401 or 403. Another
        error of one page leaves the thesis as it is, so that it does not stop every run.
        """
        return self._call(f"{self._config.url}/handle/{thesis_id}", None, _page_found)

    def download(self, url: str) -> bytes | None:
        """Return the content of a file of a record, or None when DSpace does not hand it out.

        DSpace UK sends the address of a file from OAI on to another address. A locked file
        ends on the HTML page of the login instead of an error. The client follows a redirect
        only within the host of DSpace, each step as a request of its own within the rate.
        A redirect elsewhere, such as to a login of the university, a loop of redirects and
        another error of one file give None, so that one file does not stop every run.
        """
        host = urlsplit(self._config.url).hostname
        for _ in range(_MAX_REDIRECTS + 1):
            answer = self._call(url, None, _file_answer)
            if not isinstance(answer, _Redirect):
                return answer
            if urlsplit(answer.location).hostname != host:
                _logger.info("DSpace sends %s on to another host", url)
                return None
            url = answer.location
        _logger.warning("DSpace sends a file on more than %d times, at %s", _MAX_REDIRECTS, url)
        return None

    def _oai(self, params: Mapping[str, str]) -> OaiResponse:
        return self._call(f"{self._config.url}/oai/request", params, _oai_response)

    def _call[T](
        self,
        url: str,
        params: Mapping[str, str] | None,
        read: Callable[[httpx2.Response], T],
    ) -> T:
        config = self._config
        wait = config.first_wait_seconds
        reason = ""
        for attempt in range(1, config.attempts + 1):
            self._pace()
            retry_after: float | None = None
            try:
                response = self._client.get(url, params=params)
                if response.status_code in _PASSING_STATUS:
                    reason = f"HTTP {response.status_code}"
                    retry_after = _retry_after(response)
                else:
                    return read(response)
            except httpx2.TimeoutException:
                reason = "timeout"
            except httpx2.RequestError as err:
                # A broken connection, or a body that cannot be decoded.
                reason = type(err).__name__
            except BrokenResponse as err:
                reason = str(err)
            if attempt == config.attempts:
                break
            if retry_after is not None and retry_after > config.max_wait_seconds:
                raise Unavailable(f"DSpace asks to wait {retry_after:.0f} s ({reason}), too long")
            delay = wait if retry_after is None else retry_after
            _logger.warning(
                "DSpace: %s at %s, attempt %d of %d, next in %.0f s",
                reason,
                url,
                attempt,
                config.attempts,
                delay,
            )
            if self._wait(delay):
                raise Unavailable("stopped while waiting to ask DSpace again")
            wait = min(wait * 2, config.max_wait_seconds)
        raise Unavailable(f"DSpace did not answer {url}: {reason} after {config.attempts} attempts")

    def _pace(self) -> None:
        pause = self._next_start - time.monotonic()
        # A fraction of a second, short enough to wait out even after a stop.
        if pause > 0:
            time.sleep(pause)
        self._next_start = time.monotonic() + 1 / self._config.requests_per_second


def _oai_response(response: httpx2.Response) -> OaiResponse:
    _refuse(response, "OAI-PMH")
    if response.status_code != 200:
        raise ConfigurationError(f"OAI-PMH answered HTTP {response.status_code}")
    return parse_response(response.content)


def _page_found(response: httpx2.Response) -> bool | None:
    status = response.status_code
    if status in (401, 403, 404, 410):
        return False
    if status < 400:
        return True
    _logger.warning("DSpace answered HTTP %d for %s", status, response.request.url)
    return None


@dataclass(frozen=True, slots=True)
class _Redirect:
    location: str


def _file_answer(response: httpx2.Response) -> bytes | _Redirect | None:
    status = response.status_code
    if 300 <= status < 400:
        try:
            target = urljoin(str(response.request.url), response.headers.get("Location", ""))
        except ValueError:
            target = ""
        if target.startswith(("http://", "https://")):
            return _Redirect(target)
        _logger.warning("DSpace sends %s on to an address that is not HTTP", response.request.url)
        return None
    if status == 200:
        # The login page that a locked file leads to, never a text file of a thesis.
        kind = response.headers.get("Content-Type", "").lower()
        locked = kind.startswith(("text/html", "application/xhtml"))
        return None if locked else response.content
    if status >= 400 and status not in (401, 403, 404, 410):
        _logger.warning("DSpace answered HTTP %d for %s", status, response.request.url)
    return None


def _refuse(response: httpx2.Response, what: str) -> None:
    status = response.status_code
    if 400 <= status < 500:
        raise ConfigurationError(f"DSpace refused {what} with HTTP {status}, check dspace.url")
    if status >= 500:
        raise Unavailable(f"DSpace failed on {what} with HTTP {status}")


def _retry_after(response: httpx2.Response) -> float | None:
    value = response.headers.get("Retry-After", "").strip()
    if value.isdigit():
        return float(value)
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - datetime.now(UTC)).total_seconds())


def _oai_time(moment: datetime) -> str:
    if moment.tzinfo is None:
        raise ValueError("a time for OAI-PMH needs a time zone")
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
