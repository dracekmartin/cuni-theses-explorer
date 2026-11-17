"""Failures that a caller of the core reacts to, one class for each reaction."""

# The names say what the caller does, so they lack the suffix Error.


class ExplorerError(Exception):
    """Base of the failures that a caller of the core reacts to."""


class ConfigurationError(ExplorerError):
    """A setup, an index spec or the deployment configuration is invalid."""


class InvalidRequest(ExplorerError):  # noqa: N818
    """The input of a user is wrong."""


class NotFound(ExplorerError):  # noqa: N818
    """An unknown thesis or setup."""


class Unavailable(ExplorerError):  # noqa: N818
    """A service did not answer, also after the retries, so a later run can succeed."""
