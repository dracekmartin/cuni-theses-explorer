"""A fake access status of theses, as `explorer.catalog.access.current_access` gives it."""

from collections.abc import Collection

from explorer.domain import AccessStatus, ThesisAccess, ThesisId, Version


class FakeAccess:
    """The current version and access status of theses that a test sets."""

    def __init__(self, *public: str) -> None:
        self._access = {ThesisId(t): ThesisAccess(Version(1), AccessStatus.PUBLIC) for t in public}

    def set(
        self, thesis_id: str, version: int = 1, status: AccessStatus = AccessStatus.PUBLIC
    ) -> None:
        """Set what the catalog knows of a thesis now."""
        self._access[ThesisId(thesis_id)] = ThesisAccess(Version(version), status)

    def forget(self, thesis_id: str) -> None:
        """Remove a thesis, as if the catalog had never listed it."""
        self._access.pop(ThesisId(thesis_id), None)

    def __call__(self, thesis_ids: Collection[ThesisId]) -> dict[ThesisId, ThesisAccess]:
        """Return the theses the catalog knows, without the others."""
        return {t: self._access[t] for t in thesis_ids if t in self._access}
