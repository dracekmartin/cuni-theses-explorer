"""Fake index builds for tests, with chunks written by hand and vectors from the fake encoder.

They implement the interfaces of `explorer.search.builds` in memory, so a search runs
without PostgreSQL. `FakeDenseIndex` compares the query with every chunk, so its results
are exact.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from explorer.domain import ChunkId, ConfigurationError, ThesisId, Version
from explorer.indexes.builds import IndexBuild
from explorer.indexes.dense import NearestChunk
from explorer.models.embedding import EncoderSpec, Vector
from explorer.models.reference import ReferenceOutputs, compute_reference_outputs
from explorer.search.candidates import ChunkSource
from explorer.testing import fake_encoder

FAKE_ENCODER = EncoderSpec("embed.fake-hash.v1", {"dimension": 64})
FAKE_BUILD = IndexBuild(build_id=1, revision=1)


@dataclass(frozen=True, slots=True)
class FakeChunk:
    """A chunk of a synthetic thesis."""

    chunk_id: int
    thesis_id: str
    text: str
    version: int = 1
    source: ChunkSource = "body"


class FakeDenseIndex:
    """A dense index in memory over the chunks that a test gives.

    Its reference outputs are those of the fake encoder, unless the test gives others, such
    as those of a build made with another dimension.
    """

    def __init__(
        self,
        chunks: Sequence[FakeChunk],
        index_build: IndexBuild = FAKE_BUILD,
        encoder: EncoderSpec = FAKE_ENCODER,
        reference_outputs: ReferenceOutputs | None = None,
    ) -> None:
        if encoder.name != FAKE_ENCODER.name:
            # A query embedded by another model would not match the fake vectors of the chunks.
            raise ValueError(f"the fake index embeds only with {FAKE_ENCODER.name}")
        self._chunks = tuple(chunks)
        self._index_build = index_build
        self._encoder = encoder
        provider = fake_encoder.FACTORY.create(encoder.params, "the fake index")
        self._vectors = provider.embed_chunks([chunk.text for chunk in self._chunks])
        if reference_outputs is None:
            reference_outputs = compute_reference_outputs(provider)
        self._reference_outputs = reference_outputs

    @property
    def index_build(self) -> IndexBuild:
        return self._index_build

    @property
    def encoder(self) -> EncoderSpec:
        return self._encoder

    @property
    def reference_outputs(self) -> ReferenceOutputs:
        return self._reference_outputs

    def find_nearest(
        self, vector: Vector, count: int, ef_search: int | None = None
    ) -> tuple[NearestChunk, ...]:
        # The fake compares every chunk, so it has no candidate list to set.
        del ef_search
        # The fake encoder returns vectors of length 1, so the dot product is the cosine.
        scores = self._vectors @ vector
        found = [
            NearestChunk(
                ChunkId(chunk.chunk_id),
                ThesisId(chunk.thesis_id),
                Version(chunk.version),
                chunk.source,
                float(score),
            )
            for chunk, score in zip(self._chunks, scores, strict=True)
        ]
        return tuple(sorted(found, key=lambda chunk: (-chunk.score, chunk.chunk_id))[:count])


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
"""Chunks of six synthetic theses.

Chunks 7 and 8 have the same text, so their scores tie for every query. Thesis `fake-0005`
is in version 2 and chunk 9 comes from metadata, so tests can check versions and both
sources of chunks.
"""


def sample_index() -> FakeDenseIndex:
    """Return a `FakeDenseIndex` over `SAMPLE_CHUNKS`."""
    return FakeDenseIndex(SAMPLE_CHUNKS)


class FakeCurrentBuilds:
    """Current builds that a test sets by the name of their index spec.

    `asked` collects every name that a searcher looked up, so a test can check which specs
    a setup reads.
    """

    def __init__(
        self,
        dense: Mapping[str, FakeDenseIndex],
        every_name: FakeDenseIndex | None = None,
    ) -> None:
        self._dense = dict(dense)
        # Returned for a name missing in `dense`, so a test can load a setup with any specs.
        self._every_name = every_name
        self.asked: set[str] = set()

    def publish(self, name: str, index: FakeDenseIndex) -> None:
        """Make `index` the current build of the spec `name`, as a finished index build does."""
        self._dense[name] = index

    def find_dense_index(self, name: str) -> FakeDenseIndex:
        """Return the index the test gave for `name`, or `every_name`, and add `name` to `asked`.

        Raises:
            ConfigurationError: The test gave neither.
        """
        self.asked.add(name)
        found = self._dense.get(name, self._every_name)
        if found is None:
            raise ConfigurationError(f"the index {name!r} has no finished build")
        return found
