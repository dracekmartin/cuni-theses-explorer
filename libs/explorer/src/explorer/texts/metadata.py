"""The metadata chunks of a thesis version: its titles, keywords and abstract, one language each.

The chunks repeat the metadata chunks of the setups `bge-m3-meta-*` of experiment 05, which
read the fields of DSpace as experiment 04 did. With them, the best setup of that experiment
found known theses with MRR@10 0.948, and a thesis without a public text can be found only
through them.
"""

from collections.abc import Iterable

from explorer.domain import MetadataValue, shorten_language

_LANGUAGES = ("cs", "en")
_TITLES = ("dc.title", "dc.title.translated")


def build_metadata_chunks(metadata: Iterable[MetadataValue]) -> list[str]:
    r"""Return the Czech and then the English metadata chunk of a version, without an empty one.

    A chunk joins with line feeds the titles that it gets, the keywords of its language
    joined by commas and the abstract of its language with its whitespace collapsed. The
    first value of `dc.title` and of `dc.title.translated` goes into the English chunk when
    its language is English and into the Czech chunk otherwise, so a Slovak title lands in
    the Czech chunk. The keywords are the values of `dc.subject` in the language, split at
    `|`. The abstract is the first value of `uk.abstract.cs` or `uk.abstract.en`, and without
    it the first value of `dc.description.abstract` in the language. A value of only
    whitespace counts as missing, so the next value takes its place, unlike in experiment 05.

    For example, `dc.title` "Název" in `cs_CZ`, `dc.title.translated` "Title" in `en_US`,
    `dc.subject` "jedna|dvě" in `cs_CZ` and `uk.abstract.en` "An  abstract." give
    `["Název\njedna, dvě", "Title\nAn abstract."]`.
    """
    values = tuple(metadata)
    parts: dict[str, list[str]] = {language: [] for language in _LANGUAGES}
    for field in _TITLES:
        if (title := _find_first(values, field)) is not None:
            parts["en" if shorten_language(title.language) == "en" else "cs"].append(title.value)
    for language in _LANGUAGES:
        keywords = [
            keyword.strip()
            for item in values
            if item.field == "dc.subject" and shorten_language(item.language) == language
            for keyword in item.value.split("|")
            if keyword.strip()
        ]
        if keywords:
            parts[language].append(", ".join(keywords))
        abstract = _find_first(values, f"uk.abstract.{language}") or _find_first(
            values, "dc.description.abstract", language
        )
        if abstract is not None:
            parts[language].append(" ".join(abstract.value.split()))
    return ["\n".join(parts[language]) for language in _LANGUAGES if parts[language]]


def _find_first(
    values: tuple[MetadataValue, ...], field: str, language: str | None = None
) -> MetadataValue | None:
    return next(
        (
            item
            for item in values
            if item.field == field
            and item.value.strip()
            and (language is None or shorten_language(item.language) == language)
        ),
        None,
    )
