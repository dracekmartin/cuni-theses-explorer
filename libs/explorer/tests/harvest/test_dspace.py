from dataclasses import replace
from datetime import UTC, datetime, timedelta

import httpx2
import pytest

from explorer.domain import ConfigurationError, ThesisId, Unavailable
from explorer.harvest.dspace import DspaceClient, DspaceConfig, thesis_page_url
from explorer.testing.fake_dspace import (
    OLD_THESIS_COLLECTION,
    START,
    THESIS_COLLECTION,
    FakeDspace,
    fake_thesis,
)

_IDENTIFY = (
    b"<OAI-PMH xmlns='http://www.openarchives.org/OAI/2.0/'>"
    b"<responseDate>2026-11-01T12:00:00Z</responseDate><Identify/></OAI-PMH>"
)


class _Recorder:
    """Answers with the given steps in turn and remembers the requests and the waits."""

    def __init__(self, *steps: httpx2.Response | Exception) -> None:
        self.steps = list(steps)
        self.requests: list[httpx2.Request] = []
        self.waits: list[float] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        step = self.steps.pop(0) if len(self.steps) > 1 else self.steps[0]
        if isinstance(step, Exception):
            raise step
        return step

    def wait(self, seconds: float) -> bool:
        self.waits.append(seconds)
        return False


def _client(recorder: _Recorder, **settings: object) -> DspaceClient:
    config: dict[str, object] = {
        "url": "https://dspace.fake.test",
        "requests_per_second": 100,
        "attempts": 3,
        "first_wait_seconds": 1,
        "max_wait_seconds": 30,
    }
    config.update(settings)
    return DspaceClient(
        DspaceConfig.model_validate(config), httpx2.MockTransport(recorder.handle), recorder.wait
    )


def _ok() -> httpx2.Response:
    return httpx2.Response(200, content=_IDENTIFY)


def test_429_waits_as_long_as_retry_after_says() -> None:
    recorder = _Recorder(httpx2.Response(429, headers={"Retry-After": "7"}), _ok())
    assert _client(recorder).fetch_server_time() == datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
    assert recorder.waits == [7]
    assert len(recorder.requests) == 2


def test_retry_after_as_a_past_date_asks_for_no_wait() -> None:
    past = {"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}
    recorder = _Recorder(httpx2.Response(503, headers=past), _ok())
    _client(recorder).fetch_server_time()
    assert recorder.waits == [0]


def test_retry_after_that_is_no_number_or_date_keeps_the_usual_wait() -> None:
    recorder = _Recorder(httpx2.Response(503, headers={"Retry-After": "soon"}), _ok())
    _client(recorder).fetch_server_time()
    assert recorder.waits == [1]


def test_unknown_error_of_oai_is_refused() -> None:
    body = (
        b"<OAI-PMH xmlns='http://www.openarchives.org/OAI/2.0/'>"
        b"<responseDate>2026-11-01T12:00:00Z</responseDate>"
        b"<error code='badArgument'>bad</error></OAI-PMH>"
    )
    recorder = _Recorder(httpx2.Response(200, content=body))
    with pytest.raises(ValueError, match="badArgument"):
        _client(recorder).fetch_records(THESIS_COLLECTION, None, None)


def test_retry_after_longer_than_the_cap_is_unavailable_at_once() -> None:
    recorder = _Recorder(httpx2.Response(429, headers={"Retry-After": "3600"}), _ok())
    with pytest.raises(Unavailable, match="too long"):
        _client(recorder).fetch_server_time()
    assert len(recorder.requests) == 1


@pytest.mark.parametrize("status", [502, 503, 504])
def test_passing_server_error_is_tried_again(status: int) -> None:
    recorder = _Recorder(httpx2.Response(status), _ok())
    _client(recorder).fetch_server_time()
    assert recorder.waits == [1]
    assert len(recorder.requests) == 2


def test_waits_grow_until_the_attempts_run_out() -> None:
    recorder = _Recorder(httpx2.Response(503))
    with pytest.raises(Unavailable, match="after 4 attempts"):
        _client(recorder, attempts=4).fetch_server_time()
    assert recorder.waits == [1, 2, 4]
    assert len(recorder.requests) == 4


@pytest.mark.parametrize(
    "failure",
    [
        httpx2.ReadTimeout("slow"),
        httpx2.ConnectError("refused"),
        httpx2.RemoteProtocolError("cut off"),
        # The client raises it while it reads a body whose compression is broken.
        httpx2.DecodingError("incorrect header check"),
    ],
    ids=["timeout", "refused", "cut-off-connection", "undecodable-body"],
)
def test_failed_connection_is_tried_again(failure: Exception) -> None:
    recorder = _Recorder(failure, _ok())
    _client(recorder).fetch_server_time()
    assert len(recorder.requests) == 2


def test_first_wait_longer_than_the_cap_is_refused() -> None:
    with pytest.raises(ValueError, match="first_wait_seconds"):
        DspaceConfig(first_wait_seconds=10, max_wait_seconds=5)


def test_cut_off_body_is_tried_again() -> None:
    recorder = _Recorder(httpx2.Response(200, content=_IDENTIFY[:60]), _ok())
    _client(recorder).fetch_server_time()
    assert len(recorder.requests) == 2


def test_server_error_500_is_unavailable_without_a_retry() -> None:
    recorder = _Recorder(httpx2.Response(500), _ok())
    with pytest.raises(Unavailable, match="HTTP 500"):
        _client(recorder).fetch_server_time()
    assert len(recorder.requests) == 1


def test_wrong_address_is_a_configuration_error() -> None:
    recorder = _Recorder(httpx2.Response(404))
    with pytest.raises(ConfigurationError, match="HTTP 404"):
        _client(recorder).fetch_server_time()


def test_stop_during_a_wait_ends_the_retries() -> None:
    recorder = _Recorder(httpx2.Response(503), _ok())
    client = DspaceClient(
        DspaceConfig(url="https://dspace.fake.test", requests_per_second=100),
        httpx2.MockTransport(recorder.handle),
        wait=lambda _seconds: True,
    )
    with pytest.raises(Unavailable, match="stopped"):
        client.fetch_server_time()
    assert len(recorder.requests) == 1


def test_requests_name_the_project() -> None:
    recorder = _Recorder(_ok())
    _client(recorder).fetch_server_time()
    assert "cuni-theses-explorer" in recorder.requests[0].headers["User-Agent"]


def test_thesis_sets_follow_the_pages_and_keep_the_thesis_collections() -> None:
    fake = FakeDspace(page_size=1)
    with DspaceClient(fake.config(), fake.transport()) as client:
        assert client.fetch_thesis_sets() == (THESIS_COLLECTION, OLD_THESIS_COLLECTION)
    assert len(fake.requests) == 3


def test_one_collection_missing_from_dspace_is_a_configuration_error() -> None:
    fake = FakeDspace()
    names = ("Kvalifikační práce", "Přejmenovaná sbírka")
    with (
        DspaceClient(fake.config(thesis_collections=names), fake.transport()) as client,
        pytest.raises(ConfigurationError, match="no collection named Přejmenovaná sbírka"),
    ):
        client.fetch_thesis_sets()


def test_records_of_a_set_follow_the_tokens() -> None:
    fake = FakeDspace([fake_thesis(number) for number in range(1, 4)], page_size=2)
    with DspaceClient(fake.config(), fake.transport()) as client:
        first = client.fetch_records(THESIS_COLLECTION, None, None)
        second = client.fetch_records(THESIS_COLLECTION, None, first.token)
    assert [record.thesis_id for record in first.records] == ["fake-0001", "fake-0002"]
    assert [record.thesis_id for record in second.records] == ["fake-0003"]
    assert second.token is None
    assert first.size == second.size == 3


def test_records_ask_for_changes_since_a_time_without_an_upper_bound() -> None:
    fake = FakeDspace([fake_thesis(1)])
    since = START - timedelta(days=40)
    with DspaceClient(fake.config(), fake.transport()) as client:
        client.fetch_records(THESIS_COLLECTION, since, None)
    params = fake.requests[0].url.params
    assert params["from"] == "2026-09-22T12:00:00Z"
    assert "until" not in params


def test_stale_record_is_left_out_of_the_page() -> None:
    fake = FakeDspace([replace(fake_thesis(1), stale_duplicate=True)])
    with DspaceClient(fake.config(), fake.transport()) as client:
        page = client.fetch_records(THESIS_COLLECTION, None, None)
    assert [record.first("dc.title") for record in page.records] == ["Syntetická práce číslo 1"]


def test_refused_token_reads_the_set_again_once() -> None:
    fake = FakeDspace([fake_thesis(1)])
    with DspaceClient(fake.config(), fake.transport()) as client:
        page = client.fetch_records(THESIS_COLLECTION, None, "xoai/broken")
        with pytest.raises(Unavailable, match="refused the tokens"):
            client.fetch_records(THESIS_COLLECTION, None, "xoai/broken")
    assert [record.thesis_id for record in page.records] == ["fake-0001"]
    assert len(fake.requests) == 3


def test_window_without_changes_gives_an_empty_page() -> None:
    fake = FakeDspace([fake_thesis(1)])
    with DspaceClient(fake.config(), fake.transport()) as client:
        page = client.fetch_records(THESIS_COLLECTION, START + timedelta(days=1), None)
    assert page.records == ()
    assert page.token is None


def test_time_without_a_zone_is_refused() -> None:
    fake = FakeDspace()
    with (
        DspaceClient(fake.config(), fake.transport()) as client,
        pytest.raises(ValueError, match="zone"),
    ):
        client.fetch_records(THESIS_COLLECTION, START.replace(tzinfo=None), None)


def test_page_of_a_removed_thesis_is_missing() -> None:
    fake = FakeDspace([fake_thesis(1), replace(fake_thesis(2), page_gone=True)])
    with DspaceClient(fake.config(), fake.transport()) as client:
        assert client.page_exists(ThesisId("fake-0001")) is True
        assert client.page_exists(ThesisId("fake-0002")) is False


@pytest.mark.parametrize(("status", "expected"), [(403, False), (401, False), (500, None)])
def test_page_that_refuses_or_fails_tells_what_it_can(
    status: int, *, expected: bool | None
) -> None:
    fake = FakeDspace([fake_thesis(1)])
    fake.answer_page("fake-0001", status)
    with DspaceClient(fake.config(), fake.transport()) as client:
        assert client.page_exists(ThesisId("fake-0001")) is expected


_HTML = {"Content-Type": "text/html"}


@pytest.mark.parametrize(
    ("status", "expected"), [(200, True), (404, False), (410, False), (401, False), (403, False)]
)
def test_answer_of_the_page_tells_whether_it_exists(status: int, *, expected: bool) -> None:
    recorder = _Recorder(httpx2.Response(status, content=b"<html/>", headers=_HTML))
    assert _client(recorder).page_exists(ThesisId("fake-0001")) is expected
    assert str(recorder.requests[0].url) == "https://dspace.fake.test/handle/fake-0001"


def test_page_that_redirects_to_another_thesis_page_exists() -> None:
    recorder = _Recorder(
        httpx2.Response(301, headers={"Location": "/handle/fake-0002"}),
        httpx2.Response(200, content=b"<html/>", headers=_HTML),
    )
    assert _client(recorder).page_exists(ThesisId("fake-0001")) is True
    assert recorder.requests[-1].url.path == "/handle/fake-0002"


@pytest.mark.parametrize(
    "login",
    [
        "/login",
        "/password-login",
        "/login;jsessionid=FAKE1",
        "/Login/",
        "/login/sso",
        "/login.html",
    ],
)
def test_page_that_redirects_to_the_login_does_not_exist_publicly(login: str) -> None:
    recorder = _Recorder(
        httpx2.Response(302, headers={"Location": login}),
        httpx2.Response(200, content=b"<html>login</html>", headers=_HTML),
    )
    assert _client(recorder).page_exists(ThesisId("fake-0001")) is False


@pytest.mark.parametrize(("status", "expected"), [(404, False), (500, None)])
def test_page_whose_redirect_ends_in_an_error_tells_what_it_can(
    status: int, *, expected: bool | None
) -> None:
    recorder = _Recorder(
        httpx2.Response(301, headers={"Location": "/handle/fake-0002"}), httpx2.Response(status)
    )
    assert _client(recorder).page_exists(ThesisId("fake-0001")) is expected


def test_each_redirect_of_a_page_is_asked_again_after_a_passing_failure() -> None:
    recorder = _Recorder(
        httpx2.Response(301, headers={"Location": "/handle/fake-0002"}),
        httpx2.Response(503),
        httpx2.Response(200, content=b"<html/>", headers=_HTML),
    )
    assert _client(recorder).page_exists(ThesisId("fake-0001")) is True
    assert [r.url.path for r in recorder.requests] == [
        "/handle/fake-0001",
        "/handle/fake-0002",
        "/handle/fake-0002",
    ]


def test_redirect_without_a_target_cannot_tell_and_asks_once() -> None:
    recorder = _Recorder(httpx2.Response(302))
    assert _client(recorder).page_exists(ThesisId("fake-0001")) is None
    assert len(recorder.requests) == 1


def test_loop_of_redirects_of_a_page_cannot_tell() -> None:
    recorder = _Recorder(httpx2.Response(302, headers={"Location": "/handle/fake-0001"}))
    assert _client(recorder).page_exists(ThesisId("fake-0001")) is None
    assert len(recorder.requests) == 6


def test_page_that_redirects_to_another_host_cannot_tell() -> None:
    recorder = _Recorder(httpx2.Response(302, headers={"Location": "https://sso.fake.test/x"}))
    assert _client(recorder).page_exists(ThesisId("fake-0001")) is None
    assert len(recorder.requests) == 1


def test_page_url_joins_the_address_of_dspace_and_the_handle() -> None:
    config = DspaceConfig(url="https://dspace.fake.test")
    page = thesis_page_url(config, ThesisId("20.500.11956/184050"))
    assert page == "https://dspace.fake.test/handle/20.500.11956/184050"


_FILE = "https://dspace.fake.test/bitstream/fake-0001/2/fake-0001.pdf.txt"
_DIRECT_FILE = "https://dspace.fake.test/bitstream/handle/fake-0001/fake-0001.pdf.txt?sequence=2"


def _text(content: bytes = b"text") -> httpx2.Response:
    return httpx2.Response(200, content=content, headers={"Content-Type": "text/plain"})


@pytest.mark.parametrize(
    ("url", "direct"),
    [
        (_FILE, _DIRECT_FILE),
        (
            "https://dspace.fake.test/bitstream/20.500.11956/1000/8/work.pdf.txt",
            "https://dspace.fake.test/bitstream/handle/20.500.11956/1000/work.pdf.txt?sequence=8",
        ),
        (
            "https://dspace.fake.test/bitstream/fake-0001/2/pr%C3%A1ce.pdf.txt",
            "https://dspace.fake.test/bitstream/handle/fake-0001/pr%C3%A1ce.pdf.txt?sequence=2",
        ),
    ],
    ids=["one-part-handle", "two-part-handle", "encoded-name"],
)
def test_file_costs_one_request_at_the_address_that_dspace_redirects_to(
    url: str, direct: str
) -> None:
    recorder = _Recorder(_text())
    assert _client(recorder).download(url) == b"text"
    assert [str(request.url) for request in recorder.requests] == [direct]


def test_file_is_downloaded_after_a_retry_and_a_redirect() -> None:
    recorder = _Recorder(
        httpx2.Response(503),
        httpx2.Response(301, headers={"Location": "/bitstream/handle/fake-0001/x.txt"}),
        _text(),
    )
    assert _client(recorder).download(_FILE) == b"text"
    assert recorder.requests[-1].url.path == "/bitstream/handle/fake-0001/x.txt"


def test_file_missing_at_the_direct_address_follows_the_redirect_of_its_address() -> None:
    elsewhere = "https://dspace.fake.test/bitstream/handle/fake-0009/other.pdf.txt?sequence=5"
    recorder = _Recorder(
        httpx2.Response(404), httpx2.Response(301, headers={"Location": elsewhere}), _text()
    )
    assert _client(recorder).download(_FILE) == b"text"
    assert [str(request.url) for request in recorder.requests] == [_DIRECT_FILE, _FILE, elsewhere]


def test_404_after_a_redirect_of_the_direct_address_sends_the_client_to_its_address() -> None:
    elsewhere = "https://dspace.fake.test/bitstream/handle/fake-0009/other.pdf.txt?sequence=5"
    recorder = _Recorder(
        httpx2.Response(301, headers={"Location": elsewhere}), httpx2.Response(404), _text()
    )
    assert _client(recorder).download(_FILE) == b"text"
    assert [str(request.url) for request in recorder.requests] == [_DIRECT_FILE, elsewhere, _FILE]


def test_file_missing_at_both_addresses_gives_nothing_after_three_requests() -> None:
    recorder = _Recorder(
        httpx2.Response(404),
        httpx2.Response(301, headers={"Location": _DIRECT_FILE}),
        httpx2.Response(404),
    )
    assert _client(recorder).download(_FILE) is None
    assert [str(request.url) for request in recorder.requests] == [
        _DIRECT_FILE,
        _FILE,
        _DIRECT_FILE,
    ]


@pytest.mark.parametrize(
    "url",
    [
        "https://dspace.fake.test/bitstream/handle/fake-0001/2/fake-0001.pdf.txt",
        "https://dspace.fake.test/bitstream/handle/2/fake-0001.pdf.txt",
        "https://dspace.fake.test/bitstream/fake-0001/fake-0001.pdf.txt",
        "https://dspace.fake.test/bitstream/fake-0001/2/fake-0001.pdf.txt?download=1",
        "https://dspace.fake.test/files/fake-0001/2/fake-0001.pdf.txt",
        "https://mirror.fake.test/bitstream/fake-0001/2/fake-0001.pdf.txt",
    ],
    ids=[
        "handle-form",
        "handle-without-handle",
        "no-sequence",
        "query",
        "other-path",
        "other-host",
    ],
)
def test_file_address_of_another_form_is_asked_as_it_is(url: str) -> None:
    recorder = _Recorder(_text())
    assert _client(recorder).download(url) == b"text"
    assert [str(request.url) for request in recorder.requests] == [url]


def test_locked_file_that_leads_to_the_login_page_gives_nothing() -> None:
    recorder = _Recorder(
        httpx2.Response(302, headers={"Location": "/login"}),
        httpx2.Response(200, content=b"<html>login</html>", headers={"Content-Type": "text/html"}),
    )
    assert _client(recorder).download(_FILE) is None


def test_loop_of_redirects_gives_nothing_without_a_retry() -> None:
    recorder = _Recorder(httpx2.Response(302, headers={"Location": "/bitstream/again"}))
    assert _client(recorder).download(_FILE) is None
    assert len(recorder.requests) == 6


@pytest.mark.parametrize(
    "location",
    ["ftp://dspace.fake.test/x", "https://login.elsewhere.test/sso", "http://", "http://[bad/x"],
    ids=["not-http", "other-host", "no-host", "malformed"],
)
def test_redirect_out_of_dspace_gives_nothing_without_a_retry(location: str) -> None:
    recorder = _Recorder(httpx2.Response(302, headers={"Location": location}))
    assert _client(recorder).download(_FILE) is None
    assert len(recorder.requests) == 1


@pytest.mark.parametrize("kind", ["Text/HTML; charset=UTF-8", "application/xhtml+xml"])
def test_login_page_of_any_html_type_gives_nothing(kind: str) -> None:
    recorder = _Recorder(httpx2.Response(200, content=b"<html/>", headers={"Content-Type": kind}))
    assert _client(recorder).download(_FILE) is None


@pytest.mark.parametrize("status", [403, 410, 500])
def test_file_that_dspace_does_not_hand_out_gives_nothing(status: int) -> None:
    recorder = _Recorder(httpx2.Response(status))
    assert _client(recorder).download(_FILE) is None
    assert len(recorder.requests) == 1


def test_files_of_the_fake_dspace_follow_the_same_ways() -> None:
    fake = FakeDspace([fake_thesis(1), fake_thesis(2)])
    fake.lock_text("fake-0002")
    with DspaceClient(fake.config(), fake.transport()) as client:
        assert client.download(f"{fake.url}/bitstream/fake-0001/2/fake-0001.pdf.txt")
        assert len(fake.requests) == 1
        assert client.download(f"{fake.url}/bitstream/fake-0002/2/fake-0002.pdf.txt") is None
        assert len(fake.requests) == 3


def test_fake_dspace_redirects_a_file_as_dspace_does() -> None:
    fake = FakeDspace([fake_thesis(1)])
    with httpx2.Client(transport=fake.transport()) as client:
        answer = client.get(f"{fake.url}/bitstream/fake-0001/2/fake-0001.pdf.txt")
    assert answer.status_code == 301
    assert answer.headers["Location"] == "/bitstream/handle/fake-0001/fake-0001.pdf.txt?sequence=2"
