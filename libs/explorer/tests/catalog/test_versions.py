from dataclasses import replace

from hypothesis import given
from hypothesis import strategies as st

from explorer.catalog.versions import hash_content
from explorer.testing.records import BODY_PDF, BODY_TEXT, build_file, build_record


def test_hash_ignores_the_fields_of_access() -> None:
    title = ("dc.title", "Zkušební název", "cs_CZ")
    public = build_record(title, ("uk.file-availability", "V", None))
    locked = build_record(
        title,
        ("uk.file-availability", "N", None),
        ("uk.embargo.reason", "Ochrana duševního vlastnictví", "cs_CZ"),
        access="restricted access",
        files=(replace(BODY_PDF, access="restricted access"), BODY_TEXT),
    )
    assert hash_content(public) == hash_content(locked)


def test_hash_changes_with_the_metadata_and_with_a_file() -> None:
    record = build_record(("dc.title", "Zkušební název", "cs_CZ"))
    retitled = build_record(("dc.title", "Opravený název", "cs_CZ"))
    with_erratum = replace(record, files=(*record.files, build_file("ORIGINAL", "errata.pdf")))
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
    assert hash_content(build_record(*values)) == hash_content(build_record(*shuffled))
