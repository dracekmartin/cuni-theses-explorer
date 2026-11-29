"""Synthetic records of one thesis, for tests of the code that reads a record without DSpace.

Every record belongs to the thesis `fake-0001`. Unless a test passes other files, it has the
body `BODY_PDF` with its extracted text `BODY_TEXT`.
"""

from datetime import UTC, datetime

from explorer.domain import MetadataValue, ThesisFile, ThesisId, ThesisRecord


def build_file(
    bundle: str, name: str, size: int = 100, description: str | None = None
) -> ThesisFile:
    """Return a PDF in the bundle `ORIGINAL`, or a plain text in any other bundle.

    Every file has the sequence number 1, no access of its own and an MD5 of zeros.
    """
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


# Written out, so that a test fails when the description that marks the body changes.
BODY_PDF = build_file("ORIGINAL", "work.pdf", description="Text práce")
BODY_TEXT = build_file("TEXT", "work.pdf.txt")


def build_record(
    *metadata: tuple[str, str, str | None],
    access: str | None = None,
    files: tuple[ThesisFile, ...] = (BODY_PDF, BODY_TEXT),
) -> ThesisRecord:
    """Return a record with the given values, each as a field, a value and a language."""
    return ThesisRecord(
        thesis_id=ThesisId("fake-0001"),
        datestamp=datetime(2026, 11, 1, tzinfo=UTC),
        deleted=False,
        collection="col_fake_theses",
        metadata=tuple(MetadataValue(*item) for item in metadata),
        files=files,
        access=access,
    )
