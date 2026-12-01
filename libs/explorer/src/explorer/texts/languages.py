"""Language detectors, the replaceable parts that find the language of a text.

A setup names the detector of its queries, so the evaluation can compare setups that
differ only in it. The first detector, `language.simplemma.v1`, keeps the rule of
`detect_language_and_share`, which the chunker still calls itself. The library simplemma
looks up the words of a text in the dictionary of each language. A word is a run of at
least three letters, and simplemma reads the 100 most common distinct words. It leaves out
the words with a capital letter, unless at least four in five words have one. When the two
best languages know the same share, simplemma counts again with up to 1,000 words, digits
and hyphens included and capital letters kept, and the second count decides.
"""

from collections.abc import Sequence
from typing import Protocol

import simplemma

from explorer.config import ConfigModel
from explorer.domain import Language
from explorer.registry import Factory, Kind

# Below half of the words known, a text is more likely a name, a code, a formula or a text
# in another language.
_MIN_SHARE = 0.5
_UNKNOWN = "unk"


class LanguageDetector(Protocol):
    """Finds the language of a text among candidate languages."""

    def detect(self, text: str, languages: Sequence[Language]) -> tuple[Language | None, float]:
        """Return one of `languages` with a confidence above 0 and up to 1, or `(None, 0.0)`.

        No language is a valid result: a name, a code or a formula has none.
        """
        ...


LANGUAGE = Kind[LanguageDetector]("language")


def detect_language_and_share(
    text: str, languages: Sequence[Language]
) -> tuple[Language | None, float]:
    """Return the language of `text` among `languages` and the share of words that it knows.

    The language whose dictionary knows the largest share of the words wins when that share
    is at least one half and larger than the share of every other language of `languages`.
    Otherwise the result is `(None, 0.0)`. For example, among Czech and English,
    `Edukace kojících žen` gives `(Language.CS, 0.5)`: `Edukace` has a capital letter and
    does not count, and of the other two words Czech knows one and English none.
    `ISO 9001` gives `(None, 0.0)`, because Czech and English know the same share.
    """
    scores = simplemma.langdetect(text, lang=tuple(language.value for language in languages))
    ranked = sorted(((share, code) for code, share in scores if code != _UNKNOWN), reverse=True)
    if not ranked:
        return None, 0.0
    best_share, best = ranked[0]
    second_share = ranked[1][0] if len(ranked) > 1 else 0.0
    if best_share < _MIN_SHARE or best_share <= second_share:
        return None, 0.0
    return Language(best), best_share


class SimplemmaParams(ConfigModel):
    """The parameters of `language.simplemma.v1`, which has none."""


class SimplemmaDetector:
    """The detector `language.simplemma.v1`, whose confidence is the share of known words."""

    def detect(self, text: str, languages: Sequence[Language]) -> tuple[Language | None, float]:
        return detect_language_and_share(text, languages)


FACTORY = Factory(
    params_model=SimplemmaParams,
    build=lambda _params: SimplemmaDetector(),
    contract_params=SimplemmaParams(),
)
