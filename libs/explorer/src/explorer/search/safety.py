"""The check of a query for safety, which `PlatformWrapper` runs before every searcher.

No setup can switch it off. So far it checks only that the query is neither empty nor too
long.
"""

from explorer.domain import InvalidRequest

# The longest query of the evaluation set v1 has 279 characters, a chunk at most 1,000.
MAX_QUERY_CHARACTERS = 1000


def check_query(text: str, max_characters: int = MAX_QUERY_CHARACTERS) -> str:
    """Return the query without spaces around it, or raise InvalidRequest.

    The message names the rule that refused the query, never the query.
    """
    stripped = text.strip()
    if not stripped:
        raise InvalidRequest("the query is empty")
    if len(stripped) > max_characters:
        raise InvalidRequest(f"the query is longer than {max_characters} characters")
    return stripped
