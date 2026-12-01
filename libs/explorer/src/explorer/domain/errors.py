"""Failures that a caller of the core reacts to, one class for each reaction.

`InvalidRequest`, `NotFound` and `Unavailable` are named for what happened, the name that
a caller reads in an `except` clause, so they lack the suffix Error.
"""


class ExplorerError(Exception):
    """Base of the failures that a caller of the core reacts to."""


class ConfigurationError(ExplorerError):
    """The configuration, or the data that it needs, does not let the program run.

    For example, a setup names an unknown step, a chunking has other settings than its
    stored chunks, or a command needs data that another command has not made yet. The run
    fails the same way until someone changes the configuration or runs that command, so
    a batch command exits with 78 and the API answers 503.
    """


class InvalidRequest(ExplorerError):
    """The input of a user is wrong, and the API answers 400."""


class NotFound(ExplorerError):
    """An unknown thesis or setup, for which the API answers 404."""


class Unavailable(ExplorerError):
    """A service or the database failed in a way that a later attempt can get past.

    Examples are no answer after the retries, a lost connection, a lock conflict and
    a statement over its time limit. The API answers 503 and a batch command exits with 75.
    """
