import pytest

from explorer.domain import Language
from explorer.models.embedding import EncoderSpec
from explorer.search.analysis import QueryAnalyzer, query_language
from explorer.testing import fake_encoder

_ENCODER = EncoderSpec("embed.fake-hash.v1", {"dimension": 32})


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
    assert query_language(text)[0] is language


def test_confidence_is_the_share_of_known_words() -> None:
    assert query_language("neural networks for image segmentation") == (Language.EN, 1.0)
    assert query_language("ISO 9001") == (None, 0.0)


def test_analyzer_embeds_the_query_with_each_encoder_of_the_setup() -> None:
    encoder = fake_encoder.FACTORY.create(_ENCODER.params, "test")
    query = QueryAnalyzer({_ENCODER.key: encoder}).analyze("sluneční energie", Language.EN)
    assert query.ui_language is Language.EN
    assert query.language is Language.CS
    assert query.find_embedding(_ENCODER).shape == (encoder.dimension,)


def test_query_without_the_embedding_of_an_encoder_is_a_bug() -> None:
    query = QueryAnalyzer({}).analyze("sluneční energie", None)
    with pytest.raises(ValueError, match=r"no embedding of embed\.fake-hash\.v1"):
        query.find_embedding(_ENCODER)
