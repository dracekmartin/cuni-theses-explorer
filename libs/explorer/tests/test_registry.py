from importlib.metadata import EntryPoint

import pytest
from pydantic import Field

from explorer import registry as registry_module
from explorer.config import ConfigModel
from explorer.domain import ConfigurationError
from explorer.registry import Factory, Kind, Need, Registry

WORDS = Kind[str]("test-words")
NUMBERS = Kind[int]("test-numbers")


class RepeatParams(ConfigModel):
    word: str
    times: int = Field(default=2, ge=1)


def _repeat(params: RepeatParams) -> str:
    return params.word * params.times


def _times(params: RepeatParams) -> int:
    return params.times


REPEAT = Factory(params_model=RepeatParams, build=_repeat, contract_params=RepeatParams(word="a"))


def _registry() -> Registry:
    registry = Registry()
    registry.add(WORDS, "words.repeat.v1", REPEAT)
    return registry


def _entry_points(monkeypatch: pytest.MonkeyPatch, point: EntryPoint) -> None:
    def found(group: str) -> list[EntryPoint]:
        return [point] if group == point.group else []

    monkeypatch.setattr(registry_module, "entry_points", found)


def test_part_is_built_from_its_parameters_with_defaults() -> None:
    factory = _registry().get(WORDS, "words.repeat.v1").load()
    assert factory.create({"word": "ab"}, "setup.toml") == "abab"


def test_contract_configuration_builds_the_part() -> None:
    assert _registry().get(WORDS, "words.repeat.v1").load().create_with_contract_params() == "aa"


def test_wrong_parameters_are_a_configuration_error() -> None:
    factory = _registry().get(WORDS, "words.repeat.v1").load()
    with pytest.raises(ConfigurationError, match="times"):
        factory.create({"word": "a", "times": 0}, "setup.toml")


def test_unknown_name_is_a_configuration_error() -> None:
    with pytest.raises(ConfigurationError, match=r"unknown test-words 'words.missing.v1'"):
        _registry().get(WORDS, "words.missing.v1")


def test_name_of_another_kind_is_a_configuration_error() -> None:
    with pytest.raises(ConfigurationError, match="is a test-words, not a test-numbers"):
        _registry().get(NUMBERS, "words.repeat.v1")


@pytest.mark.parametrize("name", ["words.repeat", "words.repeat.v0", "Words.repeat.v1", "v1"])
def test_name_without_a_version_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match="needs a version"):
        Registry().add(WORDS, name, REPEAT)


def test_name_is_registered_once() -> None:
    registry = _registry()
    with pytest.raises(ValueError, match="registered twice"):
        registry.add(WORDS, "words.repeat.v1", REPEAT)


def test_names_are_sorted_and_of_one_kind() -> None:
    registry = Registry()
    registry.add(WORDS, "words.b.v1", REPEAT)
    registry.add(WORDS, "words.a.v2", REPEAT)
    registry.add(NUMBERS, "numbers.times.v1", Factory(RepeatParams, _times, REPEAT.contract_params))
    assert registry.names(WORDS) == ("words.a.v2", "words.b.v1")


def test_fake_and_needs_come_from_the_factory() -> None:
    registry = Registry()
    registry.add(
        WORDS, "words.fake.v1", Factory(RepeatParams, _repeat, REPEAT.contract_params, fake=True)
    )
    registry.add(
        WORDS,
        "words.db.v1",
        Factory(RepeatParams, _repeat, REPEAT.contract_params, frozenset({Need.DB})),
    )
    assert registry.get(WORDS, "words.fake.v1").fake
    assert registry.get(WORDS, "words.db.v1").needs == {Need.DB}


def test_entry_point_is_imported_only_when_its_part_is_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    point = EntryPoint(
        "words.external.v1", "explorer_no_such_package:FACTORY", "explorer.test-words"
    )
    _entry_points(monkeypatch, point)
    registry = Registry()
    registry.add_entry_points(WORDS)
    registration = registry.get(WORDS, "words.external.v1")
    assert registration.needs == {Need.MODEL}
    assert not registration.fake
    with pytest.raises(ModuleNotFoundError):
        registration.load()


def test_entry_point_builds_its_part_by_its_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    # An importable place for the factory, as an installed package would have.
    monkeypatch.setattr(registry_module, "TEST_FACTORY", REPEAT, raising=False)
    point = EntryPoint("words.external.v1", "explorer.registry:TEST_FACTORY", "explorer.test-words")
    _entry_points(monkeypatch, point)
    registry = Registry()
    registry.add_entry_points(WORDS)
    assert registry.get(WORDS, "words.external.v1").load().create_with_contract_params() == "aa"


@pytest.mark.parametrize(
    "factory",
    [
        Factory(RepeatParams, _repeat, REPEAT.contract_params, fake=True),
        Factory(RepeatParams, _repeat, REPEAT.contract_params, frozenset({Need.DB})),
    ],
    ids=["fake", "needs-db"],
)
def test_entry_point_cannot_break_what_its_registration_promised(
    monkeypatch: pytest.MonkeyPatch, factory: Factory[str, RepeatParams]
) -> None:
    monkeypatch.setattr(registry_module, "TEST_FACTORY", factory, raising=False)
    point = EntryPoint("words.external.v1", "explorer.registry:TEST_FACTORY", "explorer.test-words")
    _entry_points(monkeypatch, point)
    registry = Registry()
    registry.add_entry_points(WORDS)
    with pytest.raises(TypeError, match="is a fake or needs more than a model"):
        registry.get(WORDS, "words.external.v1").load()


def test_kinds_with_one_name_are_still_two_kinds() -> None:
    other = Kind[str]("test-words")
    with pytest.raises(ConfigurationError, match="is a test-words, not a test-words"):
        _registry().get(other, "words.repeat.v1")


def test_entry_point_has_to_name_a_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    _entry_points(
        monkeypatch, EntryPoint("words.wrong.v1", "explorer.registry:Need", "explorer.test-words")
    )
    registry = Registry()
    registry.add_entry_points(WORDS)
    with pytest.raises(TypeError, match="is not a Factory"):
        registry.get(WORDS, "words.wrong.v1").load()
