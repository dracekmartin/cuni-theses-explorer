import pytest

from explorer.harvest.oai import DspaceConfig, OaiClient

pytestmark = pytest.mark.network


def test_dspace_answers_in_the_shape_that_synchronization_reads() -> None:
    # Only booleans reach the asserts, so a failure prints no metadata of a thesis.
    with OaiClient(DspaceConfig()) as client:
        client.server_time()
        sets = client.thesis_sets()
        page = client.records(sets[0], None, None)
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
