from hypothesis import given
from hypothesis import strategies as st

from explorer.domain import MetadataValue
from explorer.texts.metadata import build_metadata_chunks


def _value(field: str, value: str, language: str | None = None) -> MetadataValue:
    return MetadataValue(field, value, language)


def test_example_of_the_docstring_gives_a_czech_and_an_english_chunk() -> None:
    metadata = [
        _value("dc.title", "Název", "cs_CZ"),
        _value("dc.title.translated", "Title", "en_US"),
        _value("dc.subject", "jedna|dvě", "cs_CZ"),
        _value("uk.abstract.en", "An  abstract.", "en_US"),
    ]
    assert build_metadata_chunks(metadata) == ["Název\njedna, dvě", "Title\nAn abstract."]


def test_chunk_joins_titles_keywords_and_abstract_in_this_order() -> None:
    metadata = [
        _value("uk.abstract.cs", "Abstrakt\npráce.", "cs_CZ"),
        _value("dc.subject", "teplota", "cs_CZ"),
        _value("dc.subject", "růst", "cs_CZ"),
        _value("dc.title", "Vliv teploty", "cs_CZ"),
    ]
    assert build_metadata_chunks(metadata) == ["Vliv teploty\nteplota, růst\nAbstrakt práce."]


def test_english_title_goes_into_the_english_chunk_and_others_into_the_czech_one() -> None:
    metadata = [
        _value("dc.title", "Effects of heat", "en_US"),
        _value("dc.title.translated", "Vplyv tepla", "sk_SK"),
    ]
    assert build_metadata_chunks(metadata) == ["Vplyv tepla", "Effects of heat"]


def test_title_without_a_language_goes_into_the_czech_chunk() -> None:
    assert build_metadata_chunks([_value("dc.title", "Název")]) == ["Název"]


def test_only_the_first_title_of_each_field_counts() -> None:
    metadata = [
        _value("dc.title", "První", "cs_CZ"),
        _value("dc.title", "Druhý", "cs_CZ"),
        _value("dc.title.translated", "First", "en_US"),
        _value("dc.title.translated", "Second", "en_US"),
    ]
    assert build_metadata_chunks(metadata) == ["První", "First"]


def test_keywords_split_at_the_bar_without_empty_ones_and_other_languages() -> None:
    metadata = [
        _value("dc.subject", " heat | | growth ", "en_US"),
        _value("dc.subject", "plants", "en"),
        _value("dc.subject", "teplo", "sk_SK"),
        _value("dc.subject", "Wärme", None),
    ]
    assert build_metadata_chunks(metadata) == ["heat, growth, plants"]


def test_abstract_of_the_uk_field_wins_over_the_dublin_core_one() -> None:
    metadata = [
        _value("dc.description.abstract", "Jiný abstrakt.", "cs_CZ"),
        _value("uk.abstract.cs", "Abstrakt.", "cs_CZ"),
    ]
    assert build_metadata_chunks(metadata) == ["Abstrakt."]


def test_abstract_falls_back_to_the_dublin_core_one_in_the_language() -> None:
    metadata = [
        _value("dc.description.abstract", "Abstrakt.", "cs_CZ"),
        _value("dc.description.abstract", "An\tabstract.", "en_US"),
    ]
    assert build_metadata_chunks(metadata) == ["Abstrakt.", "An abstract."]


def test_value_of_only_whitespace_leaves_its_place_to_the_next_value() -> None:
    metadata = [
        _value("dc.title", "  ", "en_US"),
        _value("dc.title", "Název", "cs_CZ"),
        _value("uk.abstract.cs", " \n ", "cs_CZ"),
        _value("dc.description.abstract", "Abstrakt.", "cs_CZ"),
    ]
    assert build_metadata_chunks(metadata) == ["Název\nAbstrakt."]


def test_empty_values_and_other_fields_give_no_chunk() -> None:
    metadata = [
        _value("dc.title", "", "cs_CZ"),
        _value("uk.abstract.en", "", "en_US"),
        _value("dc.creator", "Testová, Alena"),
    ]
    assert build_metadata_chunks(metadata) == []


_FIELDS = (
    "dc.title",
    "dc.title.translated",
    "dc.subject",
    "uk.abstract.cs",
    "uk.abstract.en",
    "dc.description.abstract",
)
_VALUES = st.lists(st.sampled_from(["slovo", "Word", " ", "|", "\n", ""]), max_size=6).map("".join)
_LANGUAGES = st.sampled_from([None, "cs_CZ", "en_US", "sk_SK", "en", ""])
_METADATA = st.lists(st.builds(MetadataValue, st.sampled_from(_FIELDS), _VALUES, _LANGUAGES))
_OTHER = st.builds(MetadataValue, st.sampled_from(["dc.creator", "dc.type"]), _VALUES, _LANGUAGES)


@given(metadata=_METADATA)
def test_version_gets_at_most_two_chunks_and_none_blank(metadata: list[MetadataValue]) -> None:
    chunks = build_metadata_chunks(metadata)
    assert len(chunks) <= 2
    assert all(chunk.strip() for chunk in chunks)


@given(metadata=_METADATA, others=st.lists(st.tuples(st.integers(0, 20), _OTHER)))
def test_other_fields_do_not_change_the_chunks(
    metadata: list[MetadataValue], others: list[tuple[int, MetadataValue]]
) -> None:
    mixed = list(metadata)
    for position, value in others:
        mixed.insert(min(position, len(mixed)), value)
    assert build_metadata_chunks(mixed) == build_metadata_chunks(metadata)


@given(metadata=_METADATA)
def test_only_the_order_within_a_field_counts(metadata: list[MetadataValue]) -> None:
    # A stable sort keeps the order of the values of each field and moves the fields.
    by_field = sorted(metadata, key=lambda value: value.field)
    assert build_metadata_chunks(by_field) == build_metadata_chunks(metadata)
