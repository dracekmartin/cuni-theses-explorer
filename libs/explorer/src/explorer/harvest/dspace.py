"""The client of DSpace: records over OAI-PMH, public pages of theses and files of records.

No other code in the application sends requests to DSpace or repeats a failed request, so
the limit of requests per second and the retries live only in `DspaceClient`.
"""

import logging
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import PurePosixPath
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
# DSpace redirects a file once, and a locked file a second time, to its login page. Pages of
# theses take the same limit, because nobody has seen how DSpace redirects them.
_MAX_REDIRECTS = 5
# The path of a file in OAI-PMH after /bitstream/: the handle, the sequence number of the file
# in its record and the name of the file.
_OAI_FILE_PATH = re.compile(
    r"(?P<handle>[^/?#]+(?:/[^/?#]+)*)/(?P<sequence>[0-9]+)/(?P<name>[^/?#]+)"
)


@dataclass(frozen=True, slots=True)
class _Redirect:
    location: str


@dataclass(frozen=True, slots=True)
class _NotFound:
    pass


class DspaceConfig(ConfigModel):
    """The table `[dspace]` of a deployment file.

    `url` is the address of DSpace without a slash at the end. DSpace offers each collection
    as an OAI-PMH set, and `explorer-batch sync` reads only the sets of the collections named
    in `thesis_collections`. The remaining fields limit how fast the client asks, how long it
    waits for an answer and how often it tries again.
    """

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
    def _check_first_wait(self) -> Self:
        # Otherwise the first retry would already wait longer than `max_wait_seconds`.
        if self.first_wait_seconds > self.max_wait_seconds:
            raise ValueError("first_wait_seconds must not exceed max_wait_seconds")
        return self


def _sleep(seconds: float) -> bool:
    time.sleep(seconds)
    return False


class DspaceClient:
    """Connections to DSpace with a limit of requests per second and retries of passing failures.

    One instance is meant for one thread, because the limit keeps its state without a lock.
    The client starts at most `requests_per_second` requests a second. After a refused,
    broken or cut-off connection, a timeout, HTTP 429, 502, 503 or 504, or an OAI-PMH answer
    that is not a whole XML document, it asks again. The wait starts at `first_wait_seconds`
    and doubles up to `max_wait_seconds`, and a header `Retry-After` replaces it.

    `Unavailable` comes when every attempt failed, when `Retry-After` asks for more than
    `max_wait_seconds`, when OAI-PMH answers with another HTTP 5xx status and when the
    program stops during a wait. A batch command such as `explorer-batch sync` then exits
    with 75, the code for "run again later". An OAI-PMH answer with HTTP 4xx other than 429
    raises `ConfigurationError`, because then `url` is wrong. The parameter `wait` of the
    constructor waits between the attempts and returns True when the program asks to stop,
    as `threading.Event.wait` does.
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
        self._client.close()

    def fetch_server_time(self) -> datetime:
        """Return the current time of DSpace.

        `explorer-batch sync` stores it when it starts, and its next run reads the records
        changed since then.
        """
        return self._ask_oai({"verb": "Identify"}).response_date

    def fetch_thesis_sets(self) -> tuple[str, ...]:
        """Return the OAI-PMH sets of the collections named in `thesis_collections`.

        A name that no collection has raises `ConfigurationError`, because otherwise the
        theses of a renamed collection would stop being read and nobody would notice.
        """
        found: list[tuple[str, str]] = []
        params: dict[str, str] = {"verb": "ListSets"}
        while True:
            response = self._ask_oai(params)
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

    def fetch_records(self, set_spec: str, since: datetime | None, token: str | None) -> RecordPage:
        """Return the next page of records of a set, those changed since `since` or all of them.

        `token` None asks for the first page, and each page except the last carries the
        resumption token of the next one. The request has no upper bound of time, so a record
        that changes during the reading stays in the list and the positions that later tokens
        hold stay valid.

        DSpace may refuse a token with the error `badResumptionToken`. The set then starts
        again from its first page, once per set for the life of the client, and a second
        refusal raises `Unavailable`. The error `noRecordsMatch` gives an empty page, and
        another error raises `ValueError`.
        """
        if token is not None:
            params = {"verb": "ListRecords", "resumptionToken": token}
        else:
            params = {"verb": "ListRecords", "metadataPrefix": "xoai", "set": set_spec}
            if since is not None:
                params["from"] = _format_oai_time(since)
        response = self._ask_oai(params)
        if response.error == "badResumptionToken" and token is not None:
            # A token that DSpace keeps refusing would read the first page forever.
            if set_spec in self._restarted:
                raise Unavailable(f"DSpace refused the tokens of set {set_spec} twice")
            self._restarted.add(set_spec)
            _logger.warning("DSpace refused the token of set %s, reading the set again", set_spec)
            # Saving a record twice changes nothing, so the set may start again.
            return self.fetch_records(set_spec, since, None)
        if response.error == "noRecordsMatch":
            return RecordPage((), None)
        if response.error is not None:
            raise ValueError(f"OAI-PMH answered with the error {response.error}")
        if response.stale:
            _logger.info("left out %d stale records of set %s", response.stale, set_spec)
        return RecordPage(response.records, response.token, response.size)

    def page_exists(self, thesis_id: ThesisId) -> bool | None:
        """Return whether DSpace answers the public page of a thesis, or None when it cannot tell.

        The client follows redirects as `download` does and decides by the last answer. A last
        answer 2xx that is not the login page gives True. A removed thesis answers 404 or 410,
        and a thesis that is not public answers 401 or 403 or ends on the login page, which
        gives False.

        A redirect to another host, more than five redirects and another HTTP error give None
        and leave the thesis as it is, so that one page does not stop every run. The failures
        that the client repeats end as `Unavailable` once the attempts run out.
        """
        return self._follow_redirects(thesis_page_url(self._config, thesis_id), _read_page_answer)

    def download(self, url: str) -> bytes | None:
        """Return the content of a file of a record, or None when DSpace does not hand it out.

        The DSpace of Charles University redirects the address of a file from OAI-PMH, such
        as `/bitstream/20.500.11956/1000/8/work.pdf.txt`, to
        `/bitstream/handle/20.500.11956/1000/work.pdf.txt?sequence=8`, and a locked file on
        to the HTML page where users of the university log in. In December 2026 each of the
        8,472 redirects that `explorer-batch extract` met had this form. The client asks the
        second address right away, so a file costs one request instead of two. When that
        address or an address it leads to answers 404, or the address from OAI-PMH has
        another form, the client asks the address from OAI-PMH and follows its redirects.
        A file that DSpace does not have thus costs three requests, because the address
        from OAI-PMH leads back to the same address. None of the 8,472 files answered 404.

        The client follows a redirect only within the host of `url` in `DspaceConfig`, each
        step as a request of its own within `requests_per_second`. A redirect to another
        host or without a target, more than five redirects, the login page and another HTTP
        error of one file give None, so that one file does not stop every run.
        """
        direct = _build_direct_file_url(self._config, url)
        if direct is not None:
            answer = self._follow_redirects(direct, _read_direct_file_answer)
            if not isinstance(answer, _NotFound):
                return answer
            _logger.info("DSpace has no file at %s, asking %s", direct, url)
        return self._follow_redirects(url, _read_file_answer)

    def _follow_redirects[T](
        self, url: str, read: Callable[[httpx2.Response], T | _Redirect]
    ) -> T | None:
        host = urlsplit(self._config.url).hostname
        start = url
        for _ in range(_MAX_REDIRECTS + 1):
            answer = self._get_with_retries(url, None, read)
            if not isinstance(answer, _Redirect):
                return answer
            if urlsplit(answer.location).hostname != host:
                _logger.info("DSpace sends %s on to another host", start)
                return None
            url = answer.location
        _logger.warning("DSpace sends %s on more than %d times", start, _MAX_REDIRECTS)
        return None

    def _ask_oai(self, params: Mapping[str, str]) -> OaiResponse:
        return self._get_with_retries(f"{self._config.url}/oai/request", params, _read_oai_response)

    def _get_with_retries[T](
        self,
        url: str,
        params: Mapping[str, str] | None,
        read: Callable[[httpx2.Response], T],
    ) -> T:
        config = self._config
        wait = config.first_wait_seconds
        reason = ""
        for attempt in range(1, config.attempts + 1):
            self._wait_for_rate_limit()
            retry_after: float | None = None
            try:
                response = self._client.get(url, params=params)
                if response.status_code in _PASSING_STATUS:
                    reason = f"HTTP {response.status_code}"
                    retry_after = _read_retry_after(response)
                else:
                    return read(response)
            except httpx2.TimeoutException:
                reason = "timeout"
            # A broken connection (`ReadError`) or a body that cannot be decoded
            # (`DecodingError`) can pass, so the client asks again.
            except httpx2.RequestError as err:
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

    def _wait_for_rate_limit(self) -> None:
        pause = self._next_start - time.monotonic()
        # With `requests_per_second` of 1 or more the pause is under a second, so unlike the
        # waits between attempts it does not watch for a stop.
        if pause > 0:
            time.sleep(pause)
        self._next_start = time.monotonic() + 1 / self._config.requests_per_second


def _read_oai_response(response: httpx2.Response) -> OaiResponse:
    _raise_if_refused(response, "OAI-PMH")
    if response.status_code != 200:
        raise ConfigurationError(f"OAI-PMH answered HTTP {response.status_code}")
    return parse_response(response.content)


def thesis_page_url(config: DspaceConfig, thesis_id: ThesisId) -> str:
    """Return the address of the public page of a thesis in DSpace.

    For example `https://dspace.cuni.cz/handle/20.500.11956/184050`, from `url` of
    `DspaceConfig` and the handle of the thesis.
    """
    return f"{config.url}/handle/{thesis_id}"


def _read_page_answer(response: httpx2.Response) -> bool | _Redirect | None:
    status = response.status_code
    if 300 <= status < 400:
        return _find_redirect(response)
    if status in (401, 403, 404, 410):
        return False
    if status < 300:
        return not _is_login_page(response.request.url)
    _logger.warning("DSpace answered HTTP %d for %s", status, response.request.url)
    return None


def _is_login_page(url: httpx2.URL) -> bool:
    # A locked file of DSpace UK ends on its login page, which the fake DSpace has at `/login`.
    # Where a thesis page that is not public leads has not been seen, so any part of the path
    # that ends in `login` counts, ignoring case, an extension and `;jsessionid` after it.
    parts = url.path.lower().split("/")
    return any(PurePosixPath(part.split(";")[0]).stem.endswith("login") for part in parts)


def _find_redirect(response: httpx2.Response) -> _Redirect | None:
    location = response.headers.get("Location", "")
    if not location:
        _logger.warning("DSpace redirects %s without a target", response.request.url)
        return None
    try:
        target = urljoin(str(response.request.url), location)
    except ValueError:
        target = ""
    if target.startswith(("http://", "https://")):
        return _Redirect(target)
    _logger.warning("DSpace sends %s on to an address that is not HTTP", response.request.url)
    return None


def _build_direct_file_url(config: DspaceConfig, url: str) -> str | None:
    start = f"{config.url}/bitstream/"
    found = _OAI_FILE_PATH.fullmatch(url.removeprefix(start)) if url.startswith(start) else None
    if found is None or found["handle"].partition("/")[0] == "handle":
        return None
    return f"{start}handle/{found['handle']}/{found['name']}?sequence={found['sequence']}"


def _read_direct_file_answer(response: httpx2.Response) -> bytes | _Redirect | _NotFound | None:
    if response.status_code == 404:
        return _NotFound()
    return _read_file_answer(response)


def _read_file_answer(response: httpx2.Response) -> bytes | _Redirect | None:
    status = response.status_code
    if 300 <= status < 400:
        return _find_redirect(response)
    if status == 200:
        # HTML is the login page that a locked file leads to, because the text file of
        # a thesis is plain text.
        kind = response.headers.get("Content-Type", "").lower()
        locked = kind.startswith(("text/html", "application/xhtml"))
        return None if locked else response.content
    if status >= 400 and status not in (401, 403, 404, 410):
        _logger.warning("DSpace answered HTTP %d for %s", status, response.request.url)
    return None


def _raise_if_refused(response: httpx2.Response, what: str) -> None:
    status = response.status_code
    if 400 <= status < 500:
        raise ConfigurationError(f"DSpace refused {what} with HTTP {status}, check dspace.url")
    if status >= 500:
        raise Unavailable(f"DSpace failed on {what} with HTTP {status}")


def _read_retry_after(response: httpx2.Response) -> float | None:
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


def _format_oai_time(moment: datetime) -> str:
    if moment.tzinfo is None:
        raise ValueError("a time for OAI-PMH needs a time zone")
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
