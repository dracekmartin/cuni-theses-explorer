"""A fake access status of theses for tests, in place of the catalog.

`FakeAccess` is an `AccessLookup`, like `explorer.catalog.access.current_access` with its
connection. It returns what the test set, and a thesis that the test did not set is missing
from the result.
"""

from collections.abc import Collection

from explorer.domain import AccessStatus, ThesisAccess, ThesisId, Version


class FakeAccess:
    """The current version and access status of theses that a test sets.

    The theses given to the constructor are public in version 1.
    """

    def __init__(self, *public: str) -> None:
        self._access = {ThesisId(t): ThesisAccess(Version(1), AccessStatus.PUBLIC) for t in public}

    def set(
        self, thesis_id: str, version: int = 1, status: AccessStatus = AccessStatus.PUBLIC
    ) -> None:
        """Set the current version and access status of a thesis."""
        self._access[ThesisId(thesis_id)] = ThesisAccess(Version(version), status)

    def forget(self, thesis_id: str) -> None:
        """Remove a thesis, as if the catalog had never listed it."""
        self._access.pop(ThesisId(thesis_id), None)

    def __call__(self, thesis_ids: Collection[ThesisId]) -> dict[ThesisId, ThesisAccess]:
        """Return the access of each thesis in `thesis_ids` that the test set."""
        return {t: self._access[t] for t in thesis_ids if t in self._access}
