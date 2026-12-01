import pytest
from hypothesis import given
from hypothesis import strategies as st

from explorer.domain import Language
from explorer.registrations import builtin_registry
from explorer.registry import Need
from explorer.texts.languages import LANGUAGE, detect_language_and_share

_ALL = (Language.CS, Language.SK, Language.EN)
_CS_EN = (Language.CS, Language.EN)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Práce se zabývá vlivem teploty na růst rostlin v horských oblastech.", Language.CS),
        ("Práca sa zaoberá vplyvom teploty na rast rastlín v horských oblastiach.", Language.SK),
        ("The thesis studies how temperature affects the growth of plants.", Language.EN),
    ],
)
def test_text_gets_the_language_whose_dictionary_knows_most_words(
    text: str, expected: Language
) -> None:
    assert detect_language_and_share(text, _ALL)[0] is expected


def test_half_of_the_words_known_is_enough_when_the_rest_is_unknown() -> None:
    assert detect_language_and_share("Edukace kojících žen", _CS_EN) == (Language.CS, 0.5)


@pytest.mark.parametrize(
    ("text", "languages"),
    [
        ("growth plants xqzt qwrt zzkv", _CS_EN),
        ("ISO 9001", _CS_EN),
        ("Úvod", _ALL),
        ("Die Arbeit untersucht den Einfluss der Temperatur auf das Wachstum.", _ALL),
        ("42 !!!", _CS_EN),
        ("", _CS_EN),
    ],
    ids=[
        "below-half",
        "two-languages-tie",
        "czech-or-slovak",
        "other-language",
        "no-words",
        "empty",
    ],
)
def test_text_without_a_clear_language_has_none(text: str, languages: tuple[Language, ...]) -> None:
    assert detect_language_and_share(text, languages) == (None, 0.0)


_WORDS = st.sampled_from(
    [
        "práce",
        "teploty",
        "rostlin",
        "práca",
        "rastlín",
        "thesis",
        "growth",
        "plants",
        "Praha",
        "ISO",
        "42",
        "xqzt",
        "a",
        "the",
    ]
)


@given(st.lists(_WORDS, max_size=12).map(" ".join))
def test_language_knows_half_of_the_words_and_does_not_depend_on_the_order_of_languages(
    text: str,
) -> None:
    language, share = detect_language_and_share(text, _ALL)
    assert (language is None and share == 0.0) or (language in _ALL and 0.5 <= share <= 1.0)
    assert detect_language_and_share(text, _ALL[::-1]) == (language, share)


_REGISTRY = builtin_registry()
_MARKS = {Need.DB: pytest.mark.db, Need.MODEL: pytest.mark.model}


def _detectors() -> list[object]:
    return [
        pytest.param(
            name,
            marks=[_MARKS[need] for need in sorted(_REGISTRY.get(LANGUAGE, name).needs)],
            id=name,
        )
        for name in _REGISTRY.names(LANGUAGE)
    ]


@pytest.mark.parametrize("name", _detectors())
@given(st.lists(_WORDS, max_size=12).map(" ".join))
def test_every_detector_returns_a_candidate_with_a_confidence_or_none(name: str, text: str) -> None:
    detector = _REGISTRY.get(LANGUAGE, name).load().create_with_contract_params()
    for languages in (_ALL, _CS_EN):
        language, confidence = detector.detect(text, languages)
        assert (language is None and confidence == 0.0) or (
            language in languages and 0.0 < confidence <= 1.0
        )


@given(st.lists(_WORDS, max_size=12).map(" ".join), st.sampled_from([_ALL, _CS_EN]))
def test_simplemma_detector_keeps_the_rule_of_the_module(
    text: str, languages: tuple[Language, ...]
) -> None:
    detector = _REGISTRY.get(LANGUAGE, "language.simplemma.v1").load().create({}, "test")
    assert detector.detect(text, languages) == detect_language_and_share(text, languages)
