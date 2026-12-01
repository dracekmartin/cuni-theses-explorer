import hashlib
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from explorer.domain import BodyText, ThesisId, Version
from explorer.harvest.dspace import DspaceClient
from explorer.testing.fake_dspace import FakeDspace, FakeThesis, fake_thesis
from explorer.texts.extractor import extract_texts
from explorer.texts.storage import TextStorage


def _body(fake: FakeDspace, thesis: FakeThesis, version: int = 1) -> BodyText:
    content = (thesis.body or "").encode("utf-8")
    name = f"{thesis.thesis_id}.pdf.txt"
    return BodyText(
        thesis_id=ThesisId(thesis.thesis_id),
        version=Version(version),
        url=f"{fake.url}/bitstream/{thesis.thesis_id}/2/{name}",
        size=len(content),
        md5=hashlib.md5(content, usedforsecurity=False).hexdigest(),
    )


def _extract(
    fake: FakeDspace,
    storage: TextStorage,
    texts: list[BodyText] | None,
    stopping: Callable[[], bool] = lambda: False,
) -> tuple[bool, Counter[str]]:
    counts: Counter[str] = Counter()
    with DspaceClient(fake.config(), fake.transport()) as client:
        finished = extract_texts(client, storage, texts, stopping, counts)
    return finished, counts


def _downloads(fake: FakeDspace) -> int:
    return sum(request.url.path.startswith("/bitstream/handle/") for request in fake.requests)


def _files(folder: Path) -> dict[str, bytes]:
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def test_missing_texts_are_stored_as_dspace_gives_them(tmp_path: Path) -> None:
    fake = FakeDspace([fake_thesis(1), fake_thesis(2)])
    storage = TextStorage(tmp_path)
    texts = [_body(fake, fake.thesis("fake-0001")), _body(fake, fake.thesis("fake-0002"))]
    finished, counts = _extract(fake, storage, texts)
    assert finished
    assert counts["extracted"] == 2
    assert storage.read(ThesisId("fake-0002"), Version(1)) == fake_thesis(2).body


def test_stored_text_is_not_downloaded_again(tmp_path: Path) -> None:
    fake = FakeDspace([fake_thesis(1)])
    storage = TextStorage(tmp_path)
    texts = [_body(fake, fake.thesis("fake-0001"))]
    _extract(fake, storage, texts)
    _extract(fake, storage, texts)
    assert _downloads(fake) == 1


def test_texts_that_the_catalog_no_longer_lists_are_deleted(tmp_path: Path) -> None:
    fake = FakeDspace([fake_thesis(1)])
    storage = TextStorage(tmp_path)
    storage.write(ThesisId("fake-0001"), Version(1), b"old version")
    storage.write(ThesisId("fake-0009"), Version(1), b"withdrawn thesis")
    _, counts = _extract(fake, storage, [_body(fake, fake.thesis("fake-0001"), version=2)])
    assert storage.stored_versions() == {(ThesisId("fake-0001"), Version(2))}
    assert counts["deleted"] == 2


def test_stop_while_deleting_leaves_the_rest_for_the_next_run(tmp_path: Path) -> None:
    fake = FakeDspace([fake_thesis(1)])
    storage = TextStorage(tmp_path)
    storage.write(ThesisId("fake-0008"), Version(1), b"a")
    storage.write(ThesisId("fake-0009"), Version(1), b"b")
    texts = [_body(fake, fake.thesis("fake-0001"))]
    calls: Counter[str] = Counter()

    def after_one() -> bool:
        calls["stopping"] += 1
        return calls["stopping"] > 1

    assert not _extract(fake, storage, texts, stopping=after_one)[0]
    assert len(storage.stored_versions()) == 1
    assert _extract(fake, storage, texts)[0]
    assert storage.stored_versions() == {(ThesisId("fake-0001"), Version(1))}


def test_catalog_without_a_snapshot_deletes_nothing(tmp_path: Path) -> None:
    storage = TextStorage(tmp_path)
    storage.write(ThesisId("fake-0001"), Version(1), b"text")
    assert _extract(FakeDspace(), storage, None)[0]
    assert storage.stored_versions() == {(ThesisId("fake-0001"), Version(1))}


def test_empty_list_of_the_catalog_deletes_every_text(tmp_path: Path) -> None:
    storage = TextStorage(tmp_path)
    storage.write(ThesisId("fake-0001"), Version(1), b"text")
    _, counts = _extract(FakeDspace(), storage, [])
    assert storage.stored_versions() == set()
    assert counts["deleted"] == 1


def test_locked_text_is_not_stored(tmp_path: Path) -> None:
    fake = FakeDspace([fake_thesis(1)])
    text = _body(fake, fake.thesis("fake-0001"))
    fake.lock_text("fake-0001")
    storage = TextStorage(tmp_path)
    _, counts = _extract(fake, storage, [text])
    assert storage.stored_versions() == set()
    assert counts["not_handed_out"] == 1


@pytest.mark.parametrize("change", ["size", "md5"])
def test_text_that_differs_from_the_catalog_is_not_stored(tmp_path: Path, change: str) -> None:
    fake = FakeDspace([fake_thesis(1)])
    text = _body(fake, fake.thesis("fake-0001"))
    text = replace(text, size=text.size + 1) if change == "size" else replace(text, md5="0" * 32)
    storage = TextStorage(tmp_path)
    _, counts = _extract(fake, storage, [text])
    assert storage.stored_versions() == set()
    assert counts["mismatched"] == 1


@pytest.mark.parametrize("downloads", [1, 2, 3])
def test_stopped_extraction_continues_to_the_same_storage(tmp_path: Path, downloads: int) -> None:
    whole_fake = FakeDspace([fake_thesis(number) for number in range(1, 5)])
    whole = TextStorage(tmp_path / "whole")
    texts = [_body(whole_fake, whole_fake.thesis(f"fake-{n:04d}")) for n in range(1, 5)]
    assert _extract(whole_fake, whole, texts)[0]
    fake = FakeDspace([fake_thesis(number) for number in range(1, 5)])
    storage = TextStorage(tmp_path / "stopped")
    finished, _ = _extract(fake, storage, texts, stopping=lambda: _downloads(fake) >= downloads)
    assert not finished
    assert _extract(fake, storage, texts)[0]
    assert _files(tmp_path / "stopped") == _files(tmp_path / "whole")
    # No text was downloaded twice: the stopped and the second run fetched what one run did.
    assert _downloads(fake) == _downloads(whole_fake)
