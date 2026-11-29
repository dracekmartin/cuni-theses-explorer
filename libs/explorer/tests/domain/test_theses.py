from explorer.domain import find_body_file
from explorer.testing.records import BODY_PDF, BODY_TEXT, build_file


def test_body_is_the_text_of_the_pdf_described_as_the_text_of_the_thesis() -> None:
    review = build_file("ORIGINAL", "review.pdf", description="Posudek")
    review_text = build_file("TEXT", "review.pdf.txt", size=10_000)
    assert find_body_file([BODY_PDF, BODY_TEXT, review, review_text]) == BODY_TEXT


def test_body_without_a_description_is_the_largest_text() -> None:
    small = build_file("TEXT", "a.pdf.txt", size=10)
    large = build_file("TEXT", "b.pdf.txt", size=1000)
    files = [build_file("ORIGINAL", "a.pdf"), build_file("ORIGINAL", "b.pdf"), small, large]
    assert find_body_file(files) == large


def test_described_body_without_its_text_has_no_body() -> None:
    attachment = build_file("ORIGINAL", "attachment.pdf")
    files = [BODY_PDF, attachment, build_file("TEXT", "attachment.pdf.txt")]
    assert find_body_file(files) is None
