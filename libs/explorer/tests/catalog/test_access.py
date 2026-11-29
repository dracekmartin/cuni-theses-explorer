from dataclasses import replace

import pytest

from explorer.catalog.access import access_status
from explorer.domain import AccessStatus
from explorer.testing.records import BODY_PDF, BODY_TEXT, build_record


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
    record = build_record(
        *metadata,
        access=record_access,
        files=(BODY_PDF, replace(BODY_TEXT, access=file_access)),
    )
    assert access_status(record) is expected
