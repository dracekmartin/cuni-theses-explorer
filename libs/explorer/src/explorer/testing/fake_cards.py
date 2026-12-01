"""Fake cards of theses for tests, in place of the catalog.

`FakeCards` returns cards like `explorer.catalog.cards.find_cards` with its connection. It
returns what the test set, and a thesis that the test did not set is missing from the
result.
"""

from collections.abc import Collection

from explorer.catalog.cards import Card
from explorer.domain import ThesisId


def fake_card(thesis_id: str) -> Card:
    """Return a synthetic card whose title names the thesis, such as `Práce fake-0001`."""
    return Card(
        title=f"Práce {thesis_id}",
        title_language="cs",
        authors=("Testová, Alena",),
        year=2024,
        faculty="Fakulta zkušebních věd",
        thesis_type="diplomová práce",
        defence_status="O",
    )


class FakeCards:
    """The cards of theses that a test sets.

    The theses given to the constructor get the card of `fake_card`.
    """

    def __init__(self, *thesis_ids: str) -> None:
        self._cards = {ThesisId(t): fake_card(t) for t in thesis_ids}

    def set(self, thesis_id: str, card: Card) -> None:
        """Set the card of a thesis."""
        self._cards[ThesisId(thesis_id)] = card

    def forget(self, thesis_id: str) -> None:
        """Remove the card of a thesis, as if the catalog had never listed it."""
        self._cards.pop(ThesisId(thesis_id), None)

    def __call__(self, thesis_ids: Collection[ThesisId]) -> dict[ThesisId, Card]:
        return {t: self._cards[t] for t in thesis_ids if t in self._cards}
