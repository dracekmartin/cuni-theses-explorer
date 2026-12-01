import pytest
from hypothesis import given
from hypothesis import strategies as st

from explorer.domain import Language
from explorer.texts.languages import detect_language_and_share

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
