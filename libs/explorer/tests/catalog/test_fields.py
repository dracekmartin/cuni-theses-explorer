from dataclasses import replace
from datetime import UTC, datetime

import pytest
from hypothesis import given
from hypothesis import strategies as st

from explorer.catalog.access import access_status
from explorer.catalog.fields import build_card, find_body_file, hash_content, shorten_language
from explorer.domain import AccessStatus, MetadataValue, ThesisFile, ThesisId, ThesisRecord


def _file(bundle: str, name: str, size: int = 100, description: str | None = None) -> ThesisFile:
    return ThesisFile(
        bundle=bundle,
        sequence=1,
        name=name,
        description=description,
        format="application/pdf" if bundle == "ORIGINAL" else "text/plain",
        size=size,
        url=f"https://dspace.fake.test/bitstream/fake-0001/1/{name}",
        md5="0" * 32,
        access=None,
    )


_BODY = _file("ORIGINAL", "work.pdf", description="Text práce")
_BODY_TEXT = _file("TEXT", "work.pdf.txt")


def _record(
    *metadata: tuple[str, str, str | None],
    access: str | None = None,
    files: tuple[ThesisFile, ...] = (_BODY, _BODY_TEXT),
) -> ThesisRecord:
    return ThesisRecord(
        thesis_id=ThesisId("fake-0001"),
        datestamp=datetime(2026, 11, 1, tzinfo=UTC),
        deleted=False,
        collection="col_fake_theses",
        metadata=tuple(MetadataValue(*item) for item in metadata),
        files=files,
        access=access,
    )


def test_card_reads_the_fields_of_a_result() -> None:
    record = _record(
        ("dc.title", "Zkušební název", "cs_CZ"),
        ("dc.creator", "Testová, Alena", None),
        ("dc.creator", "Zkušební, Karel", None),
        ("dc.date.issued", "2019-06-30", None),
        ("uk.faculty-name.cs", "Fakulta zkušebních věd", "cs_CZ"),
        ("dc.type", "bakalářská práce", "cs_CZ"),
        ("uk.thesis.defenceStatus", "O", None),
    )
    fields = build_card(record)
    assert fields.title == "Zkušební název"
    assert fields.title_language == "cs"
    assert fields.authors == ("Testová, Alena", "Zkušební, Karel")
    assert fields.year == 2019
    assert fields.faculty == "Fakulta zkušebních věd"
    assert fields.thesis_type == "bakalářská práce"
    assert fields.defence_status == "O"


def test_faculty_falls_back_to_the_czech_description() -> None:
    record = _record(
        ("dc.description.faculty", "Faculty of Testing", "en_US"),
        ("dc.description.faculty", "Fakulta testování", "cs_CZ"),
    )
    assert build_card(record).faculty == "Fakulta testování"


def test_record_without_title_and_year_gives_empty_fields() -> None:
    fields = build_card(_record(("dc.date.issued", "neznámý", None)))
    assert fields.title == ""
    assert fields.title_language is None
    assert fields.year is None


def test_hash_ignores_the_fields_of_access() -> None:
    title = ("dc.title", "Zkušební název", "cs_CZ")
    public = _record(title, ("uk.file-availability", "V", None))
    locked = _record(
        title,
        ("uk.file-availability", "N", None),
        ("uk.embargo.reason", "Ochrana duševního vlastnictví", "cs_CZ"),
        access="restricted access",
        files=(replace(_BODY, access="restricted access"), _BODY_TEXT),
    )
    assert hash_content(public) == hash_content(locked)


def test_hash_changes_with_the_metadata_and_with_a_file() -> None:
    record = _record(("dc.title", "Zkušební název", "cs_CZ"))
    retitled = _record(("dc.title", "Opravený název", "cs_CZ"))
    with_erratum = replace(record, files=(*record.files, _file("ORIGINAL", "errata.pdf")))
    assert hash_content(retitled) != hash_content(record)
    assert hash_content(with_erratum) != hash_content(record)


_VALUES = st.lists(
    st.tuples(
        st.sampled_from(["dc.title", "dc.creator", "dc.subject"]),
        st.text(max_size=8),
        st.sampled_from([None, "cs_CZ", "en_US"]),
    ),
    max_size=6,
)


@given(values=_VALUES, data=st.data())
def test_hash_does_not_depend_on_the_order_of_the_values(
    values: list[tuple[str, str, str | None]], data: st.DataObject
) -> None:
    shuffled = data.draw(st.permutations(values))
    assert hash_content(_record(*values)) == hash_content(_record(*shuffled))


@pytest.mark.parametrize(
    ("availability", "record_access", "file_access", "expected"),
    [
        ("V", None, None, AccessStatus.PUBLIC),
        ("V", "open access", "open access", AccessStatus.PUBLIC),
        ("P", "open access", None, AccessStatus.PUBLIC),
        ("VUK", "restricted access", None, AccessStatus.TEXT_LOCKED),
        ("N", "metadata only access", None, AccessStatus.TEXT_LOCKED),
        ("V", "open access", "restricted access", AccessStatus.TEXT_LOCKED),
        ("V", "restricted access", None, AccessStatus.TEXT_LOCKED),
        ("X", None, None, AccessStatus.TEXT_LOCKED),
        (None, None, None, AccessStatus.PUBLIC),
    ],
)
def test_access_status_follows_availability_and_the_access_of_the_body(
    availability: str | None,
    record_access: str | None,
    file_access: str | None,
    expected: AccessStatus,
) -> None:
    metadata = [] if availability is None else [("uk.file-availability", availability, None)]
    record = _record(
        *metadata,
        access=record_access,
        files=(_BODY, replace(_BODY_TEXT, access=file_access)),
    )
    assert access_status(record) is expected


def test_body_is_the_text_of_the_pdf_described_as_the_text_of_the_thesis() -> None:
    review = _file("ORIGINAL", "review.pdf", description="Posudek")
    review_text = _file("TEXT", "review.pdf.txt", size=10_000)
    assert find_body_file([_BODY, _BODY_TEXT, review, review_text]) == _BODY_TEXT


def test_body_without_a_description_is_the_largest_text() -> None:
    small = _file("TEXT", "a.pdf.txt", size=10)
    large = _file("TEXT", "b.pdf.txt", size=1000)
    files = [_file("ORIGINAL", "a.pdf"), _file("ORIGINAL", "b.pdf"), small, large]
    assert find_body_file(files) == large


def test_described_body_without_its_text_has_no_body() -> None:
    attachment = _file("ORIGINAL", "attachment.pdf")
    assert find_body_file([_BODY, attachment, _file("TEXT", "attachment.pdf.txt")]) is None


@pytest.mark.parametrize(
    ("code", "expected"),
    [("cs_CZ", "cs"), ("en-US", "en"), ("sk", "sk"), ("", None), (None, None)],
)
def test_short_language_keeps_the_two_letters(code: str | None, expected: str | None) -> None:
    assert shorten_language(code) == expected
