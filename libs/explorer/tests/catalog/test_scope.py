from pathlib import Path

import pytest

from explorer.catalog.scope import read_scope
from explorer.domain import ConfigurationError


def _file(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "corpus.txt"
    path.write_text(text, encoding="utf-8")
    return path


def test_scope_reads_one_id_per_line() -> None:
    path = Path(__file__).parents[4] / "eval" / "v1" / "corpus.txt"
    assert len(read_scope(path)) == 5029


def test_empty_lines_and_comments_count_for_nothing(tmp_path: Path) -> None:
    path = _file(tmp_path, "# corpus\n20.500.11956/1\n\nfake-0002\n  \n")
    assert read_scope(path) == {"20.500.11956/1", "fake-0002"}


def test_line_that_is_no_id_names_its_number(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match=r"corpus.txt:2: not an id"):
        read_scope(_file(tmp_path, "fake-0001\nNázev práce\n"))


def test_scope_without_an_id_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="names no thesis"):
        read_scope(_file(tmp_path, "# nothing\n"))


def test_missing_file_is_a_configuration_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="cannot read the scope"):
        read_scope(tmp_path / "missing.txt")
