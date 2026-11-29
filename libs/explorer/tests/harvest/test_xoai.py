import hashlib
from dataclasses import replace

import httpx2
import pytest

from explorer.harvest.xoai import BrokenResponse, parse_response
from explorer.testing.fake_dspace import THESIS_COLLECTION, FakeDspace, FakeThesis, fake_thesis


def _page(fake: FakeDspace, **params: str) -> bytes:
    query = {"verb": "ListRecords", "metadataPrefix": "xoai", "set": THESIS_COLLECTION}
    query.update(params)
    request = httpx2.Request("GET", fake.url + "/oai/request", params=query)
    return fake.handle(request).content


def _only_record(thesis: FakeThesis) -> bytes:
    return _page(FakeDspace([thesis]))


def test_record_gives_its_metadata() -> None:
    thesis = replace(fake_thesis(1), authors=("Testová, Alena", "Zkušební, Karel"), year=2023)
    record = parse_response(_only_record(thesis)).records[0]
    assert record.thesis_id == "fake-0001"
    assert record.datestamp == thesis.datestamp.replace(microsecond=0)
    assert record.collection == THESIS_COLLECTION
    assert record.first("dc.title") == thesis.title
    assert record.first("dc.date.issued") == "2023"
    authors = [item.value for item in record.metadata if item.field == "dc.creator"]
    assert authors == ["Testová, Alena", "Zkušební, Karel"]


def test_language_of_a_value_comes_from_its_innermost_element() -> None:
    record = parse_response(_only_record(replace(fake_thesis(1), language="en"))).records[0]
    languages = {item.field: item.language for item in record.metadata}
    assert languages["dc.title"] == "en_US"
    assert languages["dc.creator"] is None
    assert languages["uk.faculty-name.cs"] == "cs_CZ"


def test_record_keeps_the_pdf_and_its_text_without_the_thumbnail() -> None:
    thesis = fake_thesis(1)
    record = parse_response(_only_record(thesis)).records[0]
    assert {(file.bundle, file.name) for file in record.files} == {
        ("ORIGINAL", "fake-0001.pdf"),
        ("TEXT", "fake-0001.pdf.txt"),
    }
    text = next(file for file in record.files if file.bundle == "TEXT")
    body = (thesis.body or "").encode("utf-8")
    assert text.size == len(body)
    assert text.md5 == hashlib.md5(body, usedforsecurity=False).hexdigest()
    assert text.sequence == 2
    assert text.url.endswith("/bitstream/fake-0001/2/fake-0001.pdf.txt")


def test_access_of_the_record_and_of_its_files() -> None:
    thesis = replace(fake_thesis(1), drm="restricted access")
    record = parse_response(_only_record(thesis)).records[0]
    assert record.access == "restricted access"
    assert {file.access for file in record.files} == {"restricted access"}


def test_record_without_access_has_none() -> None:
    record = parse_response(_only_record(fake_thesis(1))).records[0]
    assert record.access is None


def test_deleted_record_has_no_metadata_and_no_files() -> None:
    fake = FakeDspace([fake_thesis(1)])
    fake.delete("fake-0001")
    record = parse_response(_page(fake)).records[0]
    assert record.deleted
    assert record.metadata == ()
    assert record.files == ()


def test_stale_record_with_a_space_after_the_handle_is_left_out() -> None:
    fake = FakeDspace([replace(fake_thesis(1), stale_duplicate=True)])
    response = parse_response(_page(fake))
    assert [record.first("dc.title") for record in response.records] == ["Syntetická práce číslo 1"]
    assert response.stale == 1


def test_middle_page_has_a_token_and_the_last_page_none() -> None:
    fake = FakeDspace([fake_thesis(number) for number in range(1, 4)], page_size=2)
    first = parse_response(_page(fake))
    assert len(first.records) == 2
    assert first.token is not None
    assert first.size == 3
    last = parse_response(_page(fake, verb="ListRecords", resumptionToken=first.token))
    assert [record.thesis_id for record in last.records] == ["fake-0003"]
    assert last.token is None
    assert last.size == 3


def test_single_page_has_no_token_and_no_size() -> None:
    response = parse_response(_page(FakeDspace([fake_thesis(1)])))
    assert response.token is None
    assert response.size is None


def test_error_of_oai_is_returned_with_its_code() -> None:
    response = parse_response(_page(FakeDspace(), set="col_nothing"))
    assert response.error == "noRecordsMatch"
    assert response.records == ()


def test_sets_are_returned_with_their_names() -> None:
    fake = FakeDspace(page_size=10)
    request = httpx2.Request("GET", fake.url + "/oai/request", params={"verb": "ListSets"})
    sets = parse_response(fake.handle(request).content).sets
    assert (THESIS_COLLECTION, "Kvalifikační práce") in sets


@pytest.mark.parametrize(
    "body",
    [
        b"<html><body>Maintenance</body></html>",
        b"<?xml version='1.0'?><OAI-PMH xmlns='http://www.openarchives.org/OAI/2.0/'><respo",
        b"",
        b"<OAI-PMH xmlns='http://www.openarchives.org/OAI/2.0/'><responseDate>soon"
        b"</responseDate></OAI-PMH>",
    ],
    ids=["html", "cut-off", "empty", "no-date"],
)
def test_body_that_is_not_a_whole_oai_document_is_broken(body: bytes) -> None:
    with pytest.raises(BrokenResponse):
        parse_response(body)


def test_record_without_an_identifier_is_refused() -> None:
    body = (
        b"<OAI-PMH xmlns='http://www.openarchives.org/OAI/2.0/'>"
        b"<responseDate>2026-11-01T12:00:00Z</responseDate>"
        b"<ListRecords><record><header><datestamp>2026-11-01T12:00:00Z</datestamp>"
        b"</header></record></ListRecords></OAI-PMH>"
    )
    with pytest.raises(ValueError, match="without an identifier"):
        parse_response(body)
