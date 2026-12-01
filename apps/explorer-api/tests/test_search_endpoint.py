from collections.abc import Callable, Collection
from dataclasses import astuple
from typing import get_args, override

import pytest
from fastapi.testclient import TestClient

from explorer.domain import (
    ConfigurationError,
    ExplorerError,
    Language,
    NotFound,
    ThesisAccess,
    ThesisId,
    Unavailable,
)
from explorer.harvest.dspace import DspaceConfig
from explorer.search.platform import PlatformWrapper
from explorer.search.searcher import SearchResult
from explorer.search.setups import LoadedSetup
from explorer.search.visibility import AccessLookup
from explorer.testing.fake_cards import FakeCards, fake_card
from explorer_api.app import SearchResponse, UiLanguage, create_app

_QUERY = "sluneční energie v bateriích"

type ClientFactory = Callable[[PlatformWrapper], TestClient]


class _RecordingPlatform(PlatformWrapper):
    def __init__(self, setup: LoadedSetup, access: AccessLookup) -> None:
        super().__init__(setup, access)
        self.ui_languages: list[Language | None] = []

    @override
    def search(self, text: str, ui_language: Language | None, limit: int) -> SearchResult:
        self.ui_languages.append(ui_language)
        return super().search(text, ui_language, limit)


def _search(client: TestClient, **params: str | int) -> SearchResponse:
    response = client.get("/v1/search", params=params)
    assert response.status_code == 200, response.text
    return SearchResponse.model_validate(response.json(), strict=True)


def _with_catalog_raising(platform: PlatformWrapper, error: Exception) -> PlatformWrapper:
    def lookup(_ids: Collection[ThesisId]) -> dict[ThesisId, ThesisAccess]:
        raise error

    return PlatformWrapper(platform.setup, lookup)


def test_search_returns_the_best_thesis_first(client: TestClient) -> None:
    theses = _search(client, q=_QUERY).theses
    assert theses[0].thesis_id == "fake-0001"
    scores = [thesis.score for thesis in theses]
    assert scores == sorted(scores, reverse=True)


def test_result_names_the_fingerprint_of_the_setup(
    client: TestClient, platform: PlatformWrapper
) -> None:
    assert _search(client, q=_QUERY).fingerprint == platform.setup.fingerprint


def test_each_thesis_carries_its_card_and_the_link_to_dspace(
    client: TestClient, dspace: DspaceConfig
) -> None:
    theses = _search(client, q=_QUERY).theses
    assert len(theses) > 1
    for thesis in theses:
        shown = (
            thesis.title,
            thesis.title_language,
            tuple(thesis.authors),
            thesis.year,
            thesis.faculty,
            thesis.thesis_type,
            thesis.defence_status,
        )
        assert shown == astuple(fake_card(thesis.thesis_id))
        assert thesis.dspace_url == f"{dspace.url}/handle/{thesis.thesis_id}"


def test_thesis_without_a_card_answers_500(client: TestClient, cards: FakeCards) -> None:
    cards.forget("fake-0001")
    response = client.get("/v1/search", params={"q": _QUERY})
    assert response.status_code == 500


def test_limit_caps_the_number_of_theses(client: TestClient) -> None:
    assert len(_search(client, q=_QUERY, limit=2).theses) == 2


def test_ui_language_reaches_the_platform(
    client_with: ClientFactory, platform: PlatformWrapper, access: AccessLookup
) -> None:
    recording = _RecordingPlatform(platform.setup, access)
    client = client_with(recording)
    _search(client, q=_QUERY, lang="cs")
    _search(client, q=_QUERY)
    assert recording.ui_languages == [Language.CS, None]


def test_ui_languages_are_the_languages_of_the_core() -> None:
    assert set(get_args(UiLanguage)) == {language.value for language in Language}


def test_empty_query_is_refused_with_400(client: TestClient) -> None:
    response = client.get("/v1/search", params={"q": "   "})
    assert response.status_code == 400
    assert response.json() == {"detail": "the query is empty"}


def test_too_long_query_is_refused_with_400_without_repeating_it(client: TestClient) -> None:
    query = "fake" * 251
    response = client.get("/v1/search", params={"q": query})
    assert response.status_code == 400
    assert "longer than 1000 characters" in response.json()["detail"]
    assert "fakefake" not in response.text


@pytest.mark.parametrize("params", [{"limit": 0}, {"limit": 101}, {"lang": "de"}])
def test_parameter_outside_the_specification_is_refused(
    client: TestClient, params: dict[str, str | int]
) -> None:
    response = client.get("/v1/search", params={"q": _QUERY, **params})
    assert response.status_code == 422


def test_missing_query_is_refused(client: TestClient) -> None:
    assert client.get("/v1/search").status_code == 422


def test_unavailable_catalog_answers_503_and_logs_only_the_error(
    client_with: ClientFactory, platform: PlatformWrapper, caplog: pytest.LogCaptureFixture
) -> None:
    down = Unavailable("fake-host refused the connection")
    client = client_with(_with_catalog_raising(platform, down))
    response = client.get("/v1/search", params={"q": _QUERY})
    assert response.status_code == 503
    assert "fake-host" not in response.text
    assert [r.levelname for r in caplog.records if r.name == "explorer_api.app"] == ["ERROR"]


def test_not_found_answers_404_with_its_message(
    client_with: ClientFactory, platform: PlatformWrapper
) -> None:
    missing = NotFound("unknown setup 'fake-setup'")
    client = client_with(_with_catalog_raising(platform, missing))
    response = client.get("/v1/search", params={"q": _QUERY})
    assert response.status_code == 404
    assert response.json() == {"detail": "unknown setup 'fake-setup'"}


def test_configuration_error_while_running_answers_503_and_logs_an_error(
    client_with: ClientFactory, platform: PlatformWrapper, caplog: pytest.LogCaptureFixture
) -> None:
    invalid = ConfigurationError("fake manifest changed")
    client = client_with(_with_catalog_raising(platform, invalid))
    response = client.get("/v1/search", params={"q": _QUERY})
    assert response.status_code == 503
    assert "fake manifest" not in response.text
    assert [r.levelname for r in caplog.records if r.name == "explorer_api.app"] == ["ERROR"]


def test_programming_error_answers_500_with_a_general_message(
    client_with: ClientFactory, platform: PlatformWrapper
) -> None:
    client = client_with(_with_catalog_raising(platform, ValueError("fake impossible state")))
    response = client.get("/v1/search", params={"q": _QUERY})
    assert response.status_code == 500
    assert response.json() == {"detail": "internal error"}


@pytest.mark.parametrize("error", [ValueError("fake state"), ExplorerError("fake base")])
def test_error_without_its_own_answer_reaches_the_server(
    platform: PlatformWrapper, cards: FakeCards, dspace: DspaceConfig, error: Exception
) -> None:
    failing = _with_catalog_raising(platform, error)
    app = create_app(lambda: failing, cards, dspace)
    # The test client raises what the application passes on to the server.
    with TestClient(app) as client, pytest.raises(type(error)):
        client.get("/v1/search", params={"q": _QUERY})
