from explorer.catalog.sync import build_card
from explorer.testing.records import build_record


def test_card_reads_the_fields_of_a_result() -> None:
    record = build_record(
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
    record = build_record(
        ("dc.description.faculty", "Faculty of Testing", "en_US"),
        ("dc.description.faculty", "Fakulta testování", "cs_CZ"),
    )
    assert build_card(record).faculty == "Fakulta testování"


def test_record_without_title_and_year_gives_empty_fields() -> None:
    fields = build_card(build_record(("dc.date.issued", "neznámý", None)))
    assert fields.title == ""
    assert fields.title_language is None
    assert fields.year is None
