"""Fake index builds for tests: chunks written by hand, embedded by the fake encoder."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from explorer.domain import ChunkId, ConfigurationError, ThesisId, Version
from explorer.models.embedding import EncoderSpec, Vector
from explorer.search.builds import IndexBuild
from explorer.search.candidates import ChunkRanking, ChunkSource, ScoredChunk
from explorer.testing import fake_encoder

FAKE_ENCODER = EncoderSpec("embed.fake-hash.v1", {"dimension": 64})
FAKE_BUILD = IndexBuild("fake-build-1", "fake-snapshot-1")


@dataclass(frozen=True, slots=True)
class FakeChunk:
    """A chunk of a synthetic thesis."""

    chunk_id: int
    thesis_id: str
    text: str
    version: int = 1
    source: ChunkSource = "body"


class FakeDenseIndex:
    """Searches all its chunks exactly, as the golden runs need."""

    def __init__(
        self,
        chunks: Sequence[FakeChunk],
        build: IndexBuild = FAKE_BUILD,
        encoder: EncoderSpec = FAKE_ENCODER,
    ) -> None:
        if encoder.name != FAKE_ENCODER.name:
            # A query embedded by another model would not match the fake vectors of the chunks.
            raise ValueError(f"the fake index embeds only with {FAKE_ENCODER.name}")
        self._chunks = tuple(chunks)
        self._build = build
        self._encoder = encoder
        provider = fake_encoder.FACTORY.create(encoder.params, "the fake index")
        self._vectors = provider.embed_chunks([chunk.text for chunk in self._chunks])

    @property
    def build(self) -> IndexBuild:
        """Return the build that answers."""
        return self._build

    @property
    def encoder(self) -> EncoderSpec:
        """Return the fake encoder of the chunks."""
        return self._encoder

    def find_nearest(self, vector: Vector, count: int) -> ChunkRanking:
        """Return at most `count` chunks nearest to the vector, a tie broken by the id."""
        scores = self._vectors @ vector
        return ChunkRanking.from_chunks(
            ScoredChunk(
                ChunkId(chunk.chunk_id),
                ThesisId(chunk.thesis_id),
                Version(chunk.version),
                chunk.source,
                float(score),
            )
            for chunk, score in zip(self._chunks, scores, strict=True)
        ).keep_best(count)


SAMPLE_CHUNKS = (
    FakeChunk(1, "fake-0001", "Ukládání sluneční energie do baterií v rodinných domech."),
    FakeChunk(2, "fake-0001", "Účinnost fotovoltaických panelů v zimních měsících."),
    FakeChunk(3, "fake-0002", "Strategická videohra jako nástroj výuky dějepisu."),
    FakeChunk(4, "fake-0002", "Hráči strategických her plánují své tahy dopředu."),
    FakeChunk(5, "fake-0003", "Neural networks for the segmentation of medical images."),
    FakeChunk(6, "fake-0004", "Storing solar energy in batteries of family houses."),
    FakeChunk(7, "fake-0005", "Dějiny pivovarnictví v jižních Čechách.", version=2),
    FakeChunk(8, "fake-0006", "Dějiny pivovarnictví v jižních Čechách."),
    FakeChunk(9, "fake-0006", "Abstrakt práce o historii piva a pivovarů.", source="metadata"),
)
"""Chunks of six synthetic theses. Two of them share a text, so their scores tie."""


def sample_index() -> FakeDenseIndex:
    """Return a dense index over the sample chunks."""
    return FakeDenseIndex(SAMPLE_CHUNKS)


class FakeCurrentBuilds:
    """Fake builds by the name of their index spec, which remember the names they were asked."""

    def __init__(
        self,
        dense: Mapping[str, FakeDenseIndex],
        every_name: FakeDenseIndex | None = None,
    ) -> None:
        self._dense = dict(dense)
        # Answers a name it does not know, for a setup whose index names a test cannot know.
        self._every_name = every_name
        self.asked: set[str] = set()

    def publish(self, name: str, index: FakeDenseIndex) -> None:
        """Make another build of a spec the current one, as a finished index build does."""
        self._dense[name] = index

    def find_dense_index(self, name: str) -> FakeDenseIndex:
        """Return the dense index of a spec, or raise ConfigurationError when there is none."""
        self.asked.add(name)
        found = self._dense.get(name, self._every_name)
        if found is None:
            raise ConfigurationError(f"the index {name!r} has no finished build")
        return found
