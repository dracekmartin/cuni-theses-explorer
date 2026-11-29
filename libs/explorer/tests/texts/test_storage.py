from pathlib import Path

from explorer.domain import ThesisId, Version
from explorer.texts.storage import TextStorage

_HANDLE = ThesisId("20.500.11956/184050")


def test_stored_text_reads_back_with_unix_line_ends(tmp_path: Path) -> None:
    storage = TextStorage(tmp_path)
    storage.write(_HANDLE, Version(2), "První řádek\r\nDruhý\rTřetí".encode())
    assert storage.read(_HANDLE, Version(2)) == "První řádek\nDruhý\nTřetí"


def test_text_that_is_not_stored_reads_as_nothing(tmp_path: Path) -> None:
    assert TextStorage(tmp_path).read(_HANDLE, Version(1)) is None


def test_bytes_that_are_not_utf8_become_a_replacement_character(tmp_path: Path) -> None:
    storage = TextStorage(tmp_path)
    storage.write(_HANDLE, Version(1), b"text \xff konec")
    assert storage.read(_HANDLE, Version(1)) == "text � konec"


def test_storage_lists_the_versions_it_holds_and_forgets_deleted_ones(tmp_path: Path) -> None:
    storage = TextStorage(tmp_path)
    storage.write(_HANDLE, Version(1), b"a")
    storage.write(ThesisId("fake-0002"), Version(3), b"b")
    storage.delete(_HANDLE, Version(1))
    storage.delete(_HANDLE, Version(9))
    assert storage.stored_versions() == {(ThesisId("fake-0002"), Version(3))}
    assert not storage.has(_HANDLE, Version(1))


def test_temporary_files_of_a_killed_run_are_removed(tmp_path: Path) -> None:
    storage = TextStorage(tmp_path)
    storage.write(_HANDLE, Version(1), b"a")
    path = storage.path_of(_HANDLE, Version(1))
    left = path.with_name(path.name + ".part")
    left.write_bytes(b"half")
    assert storage.remove_partial_files() == 1
    assert not left.exists()
    assert storage.stored_versions() == {(_HANDLE, Version(1))}


def test_path_of_a_handle_has_no_slash_in_its_name(tmp_path: Path) -> None:
    path = TextStorage(tmp_path).path_of(_HANDLE, Version(4))
    assert path.parent.parent == tmp_path / "texts"
    assert path.name == "20.500.11956%2F184050.v4.txt.gz"
