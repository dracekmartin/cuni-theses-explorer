"""Languages that the core tells apart."""

from enum import StrEnum


class Language(StrEnum):
    """A language of a chunk, a query or the UI, by its ISO 639-1 code.

    A text in another language, or one whose language is not clear, gets None instead. The
    language of a thesis in the metadata of DSpace is a free ISO code, such as `de`, not this
    type.
    """

    CS = "cs"
    SK = "sk"
    EN = "en"


def shorten_language(code: str | None) -> str | None:
    """Return a language code of DSpace without its region, such as `cs` for `cs_CZ`.

    `en-US` gives `en`, `cs` stays `cs`, and an empty code gives None.
    """
    if not code:
        return None
    return code.replace("-", "_").split("_")[0].strip().lower() or None
