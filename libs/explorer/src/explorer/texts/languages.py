"""The language of a query or a chunk, from the share of its words that each dictionary knows.

A query and a chunk get their language by one rule, because the fusion compares the
language of a query with the languages of the chunks. The library simplemma looks up the
words of a text in the dictionary of each language. A word is a run of at least three
letters, and simplemma reads the 100 most common distinct words. It leaves out the words
with a capital letter, unless at least four in five words have one. When the two best
languages know the same share, simplemma counts again with up to 1,000 words, digits and
hyphens included and capital letters kept, and the second count decides.
"""

from collections.abc import Sequence

import simplemma

from explorer.domain import Language

# Below half of the words known, a text is more likely a name, a code, a formula or a text
# in another language.
_MIN_SHARE = 0.5
_UNKNOWN = "unk"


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
