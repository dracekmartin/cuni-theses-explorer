import re
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from explorer.domain import ConfigurationError
from explorer.texts.chunking import load_chunking, split_text

_PIECES = st.sampled_from(
    ["Věta", "slovo", " ", "  ", "\n", "\n\n", "\t", ". ", "! ", "? ", ".", "a.b", "...", "x" * 40]
)
_TEXTS = st.lists(_PIECES, max_size=60).map("".join)


def _visible(text: str) -> str:
    return re.sub(r"\s", "", text)


# Every control character of C0 but tab, line feed and carriage return.
_CONTROLS = st.sampled_from([chr(code) for code in range(32) if code not in (9, 10, 13)])
_TEXTS_WITH_CONTROLS = st.lists(st.one_of(_PIECES, _CONTROLS), max_size=60).map("".join)


@given(text=_TEXTS_WITH_CONTROLS, limit=st.integers(min_value=1, max_value=60))
def test_chunks_keep_no_control_character_but_tab_and_line_ends(text: str, limit: int) -> None:
    chunks = split_text(text, limit)
    assert not any(re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", chunk) for chunk in chunks)
    without_controls = re.sub(r"[\x00-\x08\x0e-\x1b]", "", text)
    assert _visible("".join(chunks)) == _visible(without_controls)


def test_control_characters_go_and_those_like_whitespace_still_part_sentences() -> None:
    text = "Jedna věta.\x0cDru\x00há věta.\x1b Konec\x01.\x1cJiná."
    assert split_text(text, 12) == ["Jedna věta.", "Druhá věta.", "Konec. Jiná."]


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


def test_chunking_of_the_repository_loads() -> None:
    path = Path(__file__).parents[4] / "config" / "chunkings" / "sentences_1000.toml"
    chunking = load_chunking(path)
    assert chunking.max_chars == 1000


def test_metadata_chunking_of_the_repository_loads() -> None:
    path = Path(__file__).parents[4] / "config" / "chunkings" / "metadata_cs_en.toml"
    assert load_chunking(path).source == "metadata"


def test_chunking_in_a_file_of_another_name_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "other.toml"
    path.write_text('name = "body"\nmax_chars = 500\n', encoding="utf-8")
    with pytest.raises(ConfigurationError, match=r"name the file body\.toml"):
        load_chunking(path)


def test_chunking_without_a_source_splits_the_body(tmp_path: Path) -> None:
    path = tmp_path / "body.toml"
    path.write_text('name = "body"\nmax_chars = 500\n', encoding="utf-8")
    assert load_chunking(path).source == "body"


def test_chunking_of_the_metadata_needs_no_limit(tmp_path: Path) -> None:
    path = tmp_path / "meta.toml"
    path.write_text('name = "meta"\nsource = "metadata"\n', encoding="utf-8")
    chunking = load_chunking(path)
    assert (chunking.source, chunking.max_chars) == ("metadata", None)


@pytest.mark.parametrize(
    ("content", "problem"),
    [
        ('name = "body"\n', "needs max_chars"),
        ('name = "body"\nsource = "metadata"\nmax_chars = 500\n', "takes no max_chars"),
        ('name = "body"\nsource = "abstracts"\nmax_chars = 500\n', "source"),
    ],
    ids=["body-without-limit", "metadata-with-limit", "unknown-source"],
)
def test_chunking_with_settings_that_do_not_fit_its_source_is_refused(
    tmp_path: Path, content: str, problem: str
) -> None:
    path = tmp_path / "body.toml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ConfigurationError, match=problem):
        load_chunking(path)
