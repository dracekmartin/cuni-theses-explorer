import json
from dataclasses import MISSING, fields, replace

from hypothesis import given
from hypothesis import strategies as st

from explorer.catalog.versions import (
    decode_files,
    decode_metadata,
    encode_files,
    encode_metadata,
    hash_content,
    unescape_metadata,
)
from explorer.domain import MetadataValue, ThesisFile
from explorer.testing.records import BODY_PDF, BODY_TEXT, build_file, build_record


def test_hash_of_a_record_stays_the_same() -> None:
    # A changed way of hashing gives a new version to each thesis whose record the next
    # synchronization reads.
    record = build_record(
        ("dc.title", "Zkušební název", "cs_CZ"), ("uk.file-availability", "V", None)
    )
    expected = "17eafc5a4f2c72ff18fd82ade595309f33e1f6a4c8bf0872177e8126b1d3f8e5"
    assert hash_content(record) == expected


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


_OPTIONAL_TEXT = st.none() | st.text(max_size=8)
_FILES = st.lists(
    st.builds(
        ThesisFile,
        bundle=st.sampled_from(["ORIGINAL", "TEXT"]),
        sequence=st.integers(min_value=1, max_value=99),
        name=st.text(max_size=8),
        description=_OPTIONAL_TEXT,
        format=_OPTIONAL_TEXT,
        size=st.integers(min_value=0, max_value=10**9),
        url=st.text(max_size=8),
        md5=_OPTIONAL_TEXT,
        access=_OPTIONAL_TEXT,
    ),
    max_size=4,
)


@given(files=_FILES)
def test_stored_files_read_back_the_same_without_their_access(files: list[ThesisFile]) -> None:
    stored = json.loads(json.dumps(encode_files(files)))
    assert decode_files(stored) == [replace(file, access=None) for file in files]
    assert all("access" not in item for item in stored)


def test_no_field_of_a_file_has_a_default() -> None:
    # decode_files names every field. A field with a default could be left out of it, and
    # the type checker would not notice that the stored value is lost on reading.
    assert all(
        field.default is MISSING and field.default_factory is MISSING
        for field in fields(ThesisFile)
    )


@given(
    metadata=st.lists(
        st.builds(MetadataValue, field=st.text(), value=st.text(), language=_OPTIONAL_TEXT),
        max_size=4,
    )
)
def test_stored_metadata_reads_back_the_same_in_its_order(metadata: list[MetadataValue]) -> None:
    stored = json.loads(json.dumps(encode_metadata(metadata)))
    assert decode_metadata(stored) == tuple(metadata)


def test_entities_become_characters_also_escaped_twice_and_a_bare_name_stays_text() -> None:
    metadata = (
        MetadataValue("dc.title", "&quot;Zelená&quot; střecha", "cs_CZ"),
        MetadataValue("dc.description.abstract", "Novák &amp;amp; Svoboda, p &amp;lt; 0,05", None),
        # DSpace UK splits keywords at semicolons, also at the one that ends an entity.
        MetadataValue("dc.subject", "chůze &amp", "cs_CZ"),
        MetadataValue("dc.subject", "teachers&apos", "en_US"),
        MetadataValue("dc.title", "&#8220Zelená&#x201D; střecha", "cs_CZ"),
        MetadataValue("dc.description.abstract", "Program pro R&D; přináší", None),
        MetadataValue("dc.description.abstract", "Viz ?id=5&region=cz a sport&regenerace", None),
    )
    assert unescape_metadata(metadata) == (
        MetadataValue("dc.title", '"Zelená" střecha', "cs_CZ"),
        MetadataValue("dc.description.abstract", "Novák & Svoboda, p < 0,05", None),
        MetadataValue("dc.subject", "chůze &", "cs_CZ"),
        MetadataValue("dc.subject", "teachers'", "en_US"),
        MetadataValue("dc.title", "\u201cZelená\u201d střecha", "cs_CZ"),
        MetadataValue("dc.description.abstract", "Program pro R&D; přináší", None),
        MetadataValue("dc.description.abstract", "Viz ?id=5&region=cz a sport&regenerace", None),
    )


_ESCAPED_TEXT = st.lists(
    st.sampled_from(["&", "amp;", "quot;", "lt", "apos", "reg", ";", "#39", "#x26;", "a", " "]),
    max_size=12,
).map("".join)


@given(
    metadata=st.lists(
        st.builds(
            MetadataValue,
            field=st.sampled_from(["dc.title", "dc.subject"]),
            value=_ESCAPED_TEXT | st.text(max_size=12),
            language=_OPTIONAL_TEXT,
        ),
        max_size=4,
    )
)
def test_unescaped_metadata_stays_the_same_when_unescaped_again(
    metadata: list[MetadataValue],
) -> None:
    once = unescape_metadata(metadata)
    assert unescape_metadata(once) == once
