import hashlib

import pytest

from explorer.catalog.access import access_status
from explorer.catalog.fields import find_body_file
from explorer.domain import AccessStatus
from explorer.harvest.dspace import DspaceClient, DspaceConfig

pytestmark = pytest.mark.network


def test_dspace_answers_in_the_shape_that_synchronization_reads() -> None:
    # Only booleans reach the asserts, so a failure prints no metadata of a thesis.
    with DspaceClient(DspaceConfig()) as client:
        client.fetch_server_time()
        sets = client.fetch_thesis_sets()
        page = client.fetch_records(sets[0], None, None)
        has_records = len(page.records) > 0
        # Synchronization notices a shrinking list by this size.
        has_size = page.size is not None
        record = page.records[0]
        has_title = record.first("dc.title") is not None
        has_availability = record.first("uk.file-availability") is not None
        has_text_with_md5 = any(
            file.bundle == "TEXT" and file.md5 is not None and file.size > 0
            for file in record.files
        )
        page_exists = client.page_exists(record.thesis_id)
    assert len(sets) >= 2
    assert has_records
    assert page.token is not None
    assert has_size
    assert has_title
    assert has_availability
    assert has_text_with_md5
    assert page_exists


def test_text_of_a_public_body_matches_its_size_and_md5() -> None:
    with DspaceClient(DspaceConfig()) as client:
        page = client.fetch_records(client.fetch_thesis_sets()[0], None, None)
        bodies = [
            body
            for record in page.records
            if access_status(record) is AccessStatus.PUBLIC
            and (body := find_body_file(record.files)) is not None
        ]
        has_body = len(bodies) > 0
        content = client.download(bodies[0].url) if has_body else None
    downloaded = content is not None
    matches = (
        content is not None
        and len(content) == bodies[0].size
        and hashlib.md5(content, usedforsecurity=False).hexdigest() == bodies[0].md5
    )
    assert has_body
    assert downloaded
    assert matches
