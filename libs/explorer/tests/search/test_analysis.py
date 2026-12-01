from collections.abc import Sequence

import pytest

from explorer.domain import Language
from explorer.models.embedding import EncoderSpec
from explorer.search.analysis import QUERY_LANGUAGES, QueryAnalyzer
from explorer.testing import fake_encoder
from explorer.texts.languages import SimplemmaDetector

_ENCODER = EncoderSpec("embed.fake-hash.v1", {"dimension": 32})


def _analyzed(text: str) -> tuple[Language | None, float]:
    query = QueryAnalyzer({}, SimplemmaDetector()).analyze(text, None)
    return query.language, query.confidence


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("vliv sociálních sítí na dospívající", Language.CS),
        ("strategická videohra", Language.CS),
        ("neural networks for image segmentation", Language.EN),
        ("ISO 9001", None),
        ("H2SO4", None),
        ("42 !!!", None),
    ],
)
def test_query_is_czech_english_or_without_a_language(text: str, language: Language | None) -> None:
    assert _analyzed(text)[0] is language


def test_confidence_is_the_share_of_known_words() -> None:
    assert _analyzed("neural networks for image segmentation") == (Language.EN, 1.0)
    assert _analyzed("ISO 9001") == (None, 0.0)


class _Recording:
    def __init__(self) -> None:
        self.asked: list[tuple[str, tuple[Language, ...]]] = []

    def detect(self, text: str, languages: Sequence[Language]) -> tuple[Language | None, float]:
        self.asked.append((text, tuple(languages)))
        return Language.EN, 0.75


def test_analyzer_asks_the_detector_of_the_setup_among_czech_and_english() -> None:
    detector = _Recording()
    query = QueryAnalyzer({}, detector).analyze("sluneční energie", None)
    assert (query.language, query.confidence) == (Language.EN, 0.75)
    assert detector.asked == [("sluneční energie", QUERY_LANGUAGES)]
    assert QUERY_LANGUAGES == (Language.CS, Language.EN)


def test_analyzer_embeds_the_query_with_each_encoder_of_the_setup() -> None:
    encoder = fake_encoder.FACTORY.create(_ENCODER.params, "test")
    analyzer = QueryAnalyzer({_ENCODER.key: encoder}, SimplemmaDetector())
    query = analyzer.analyze("sluneční energie", Language.EN)
    assert query.ui_language is Language.EN
    assert query.language is Language.CS
    assert query.find_embedding(_ENCODER).shape == (encoder.dimension,)


def test_query_without_the_embedding_of_an_encoder_is_a_bug() -> None:
    query = QueryAnalyzer({}, SimplemmaDetector()).analyze("sluneční energie", None)
    with pytest.raises(ValueError, match=r"no embedding of embed\.fake-hash\.v1"):
        query.find_embedding(_ENCODER)
