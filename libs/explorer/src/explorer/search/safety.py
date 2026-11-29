"""The query safety check, which runs before every searcher and no setup can turn off.

Its purpose is to stop a query that looks for problematic places in theses, such as
personal data. So far it refuses only an empty query and a query longer than the limit,
`MAX_QUERY_CHARACTERS` by default.
"""

from explorer.domain import InvalidRequest

# Characters, over three times the longest query of the evaluation set v1, which has 279.
MAX_QUERY_CHARACTERS = 1000


def check_query(text: str, max_characters: int = MAX_QUERY_CHARACTERS) -> str:
    """Return the query without spaces around it.

    Raises:
        InvalidRequest: The query is empty or longer than `max_characters`. The message
            names the rule and never the query, so a log of the error holds no query text.
    """
    stripped = text.strip()
    if not stripped:
        raise InvalidRequest("the query is empty")
    if len(stripped) > max_characters:
        raise InvalidRequest(f"the query is longer than {max_characters} characters")
    return stripped
