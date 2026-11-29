import re
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from explorer.domain import ConfigurationError, Language
from explorer.texts.chunking import detect_language, load_chunking, split_text

_LANGUAGES = (Language.CS, Language.SK, Language.EN)
_PIECES = st.sampled_from(
    ["Věta", "slovo", " ", "  ", "\n", "\n\n", "\t", ". ", "! ", "? ", ".", "a.b", "...", "x" * 40]
)
_TEXTS = st.lists(_PIECES, max_size=60).map("".join)


def _visible(text: str) -> str:
    return re.sub(r"\s", "", text)


@given(text=_TEXTS, limit=st.integers(min_value=1, max_value=60))
def test_no_chunk_is_empty_longer_than_the_limit_or_padded(text: str, limit: int) -> None:
    for chunk in split_text(text, limit):
        assert chunk
        assert len(chunk) <= limit
        assert chunk == chunk.strip()


@given(text=_TEXTS, limit=st.integers(min_value=1, max_value=60))
def test_chunks_keep_every_visible_character_in_order(text: str, limit: int) -> None:
    assert _visible("".join(split_text(text, limit))) == _visible(text)


_SENTENCES = st.lists(
    st.lists(st.sampled_from(["věta", "slovo", "text"]), min_size=1, max_size=5).map(
        lambda words: " ".join(words) + "."
    ),
    min_size=1,
    max_size=20,
)


@given(sentences=_SENTENCES)
def test_chunks_of_short_sentences_end_where_a_sentence_ends(sentences: list[str]) -> None:
    chunks = split_text(" ".join(sentences), 40)
    assert all(chunk.endswith(".") for chunk in chunks)


def test_sentences_join_up_to_the_limit() -> None:
    assert split_text("Jedna věta. Druhá věta. Třetí.", 23) == ["Jedna věta. Druhá věta.", "Třetí."]


def test_sentence_longer_than_the_limit_is_cut_at_the_limit() -> None:
    assert split_text("abcdefghij klm. Konec.", 6) == ["abcdef", "ghij k", "lm.", "Konec."]


def test_whitespace_inside_a_sentence_stays() -> None:
    assert split_text("Řádek\njedné věty. Další", 100) == ["Řádek\njedné věty. Další"]


@pytest.mark.parametrize("text", ["", "   ", "\n\t\n"])
def test_text_without_a_visible_character_has_no_chunk(text: str) -> None:
    assert split_text(text, 10) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Práce se zabývá vlivem teploty na růst rostlin v horských oblastech.", Language.CS),
        ("Práca sa zaoberá vplyvom teploty na rast rastlín v horských oblastiach.", Language.SK),
        ("The thesis studies how temperature affects the growth of plants.", Language.EN),
        ("Tabulka 3 shows the results of the second group. Výsledky jsou zde.", Language.EN),
    ],
)
def test_language_of_a_chunk_written_in_it(text: str, expected: Language) -> None:
    assert detect_language(text, _LANGUAGES) is expected


@pytest.mark.parametrize(
    "text",
    [
        "Die Arbeit untersucht den Einfluss der Temperatur auf das Wachstum.",
        "12 34 56 7.8 9",
        "Úvod",
        "",
    ],
    ids=["other-language", "numbers", "czech-or-slovak", "empty"],
)
def test_chunk_without_a_clear_language_has_none(text: str) -> None:
    assert detect_language(text, _LANGUAGES) is None


def test_chunking_of_the_repository_loads() -> None:
    path = Path(__file__).parents[4] / "config" / "chunkings" / "sentences_1000.toml"
    chunking = load_chunking(path)
    assert chunking.max_chars == 1000
    assert chunking.languages == _LANGUAGES


def test_chunking_in_a_file_of_another_name_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "other.toml"
    path.write_text('name = "body"\nmax_chars = 500\nlanguages = ["cs"]\n', encoding="utf-8")
    with pytest.raises(ConfigurationError, match=r"name the file body\.toml"):
        load_chunking(path)
