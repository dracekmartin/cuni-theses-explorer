"""A synthetic corpus in a test database: theses of a fake DSpace with their texts and chunks.

`fill_chunks` and `SyntheticCorpus` call the same library functions as `explorer-batch
sync`, `extract`, `chunk` and `index build`, without the commands, so a test starts from
the state that those commands leave.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from explorer.catalog.runs import Outcome, finish_run, start_run
from explorer.catalog.sync import synchronize
from explorer.catalog.texts import list_body_texts
from explorer.db.connection import DatabaseConfig, connect
from explorer.domain import Language
from explorer.harvest.dspace import DspaceClient
from explorer.indexes import dense
from explorer.indexes.builds import find_or_start_build
from explorer.indexes.specs import IndexSpec
from explorer.models.embedding import EMBEDDING, EncoderCache
from explorer.registry import Registry
from explorer.testing import fake_encoder
from explorer.testing.database import TEST_PASSWORD
from explorer.testing.fake_dspace import FakeDspace, FakeThesis, fake_thesis
from explorer.testing.fake_index import FAKE_ENCODER
from explorer.texts.chunker import chunk_texts
from explorer.texts.chunking import ChunkingConfig
from explorer.texts.extractor import extract_texts
from explorer.texts.storage import TextStorage

CORPUS_CHUNKING = ChunkingConfig(name="corpus", max_chars=100, languages=(Language.CS, Language.EN))
"""A chunking with short chunks, so that the text of one synthetic thesis gives several.

English is among its languages, because one of `TOPIC_THESES` is written in English.
"""

CORPUS_INDEX = IndexSpec.model_validate(
    {
        "name": "corpus.fake-hash",
        "builder": "index.dense.v1",
        "chunking": CORPUS_CHUNKING.name,
        "encoder": {"name": FAKE_ENCODER.name, **FAKE_ENCODER.params},
    }
)
"""The index spec of `SyntheticCorpus`: the chunks of `CORPUS_CHUNKING` and the fake encoder."""

TOPIC_THESES = (
    replace(
        fake_thesis(1),
        title="Ukládání sluneční energie v rodinných domech",
        body="Ukládání sluneční energie do baterií v rodinných domech. "
        "Účinnost fotovoltaických panelů klesá v zimních měsících.",
    ),
    replace(
        fake_thesis(2),
        title="Strategické videohry ve výuce dějepisu",
        body="Strategická videohra jako nástroj výuky dějepisu. "
        "Hráči strategických her plánují své tahy dopředu.",
    ),
    replace(
        fake_thesis(3),
        title="Neural networks for medical images",
        language="en",
        body="Neural networks for the segmentation of medical images. "
        "The networks learn the shapes of organs from labelled scans.",
    ),
    replace(
        fake_thesis(4),
        title="Dějiny pivovarnictví v jižních Čechách",
        body="Dějiny pivovarnictví v jižních Čechách. "
        "Městské pivovary vařily pivo podle starých receptů.",
    ),
)
"""Four public synthetic theses on four topics, so that a query finds one of them by its words."""


def corpus_thesis(number: int, sentences: int = 4) -> FakeThesis:
    """Return the synthetic thesis `fake-NNNN` whose text has `sentences` sentences.

    Each sentence has about 60 characters and two do not fit into 100, so `CORPUS_CHUNKING`
    puts each sentence into a chunk of its own.
    """
    body = " ".join(
        f"Věta číslo {sentence} syntetické práce {number} popisuje jedno téma práce."
        for sentence in range(1, sentences + 1)
    )
    return replace(fake_thesis(number), body=body)


def fill_chunks(
    database: DatabaseConfig, fake: FakeDspace, files: Path, *, full: bool = False
) -> None:
    """Bring the catalog in step with `fake`, store the texts in `files` and chunk them.

    A second call applies changes of `fake` as the next runs of the three commands would.
    Without `full` it reads only the records whose datestamp moved since the last harvest,
    such as a correction. A withdrawal, a new thesis with an older datestamp or a text
    locked without `touch` needs `full`, a full harvest.
    """
    _synchronize(database, fake, full=full)
    _extract_and_chunk(database, fake, files)


class SyntheticCorpus:
    """Synthetic theses that fill a test database with a catalog, texts, chunks and a build.

    A new instance leaves the database empty, and the first `update` fills it. A test then
    changes `fake` with `FakeDspace.withdraw`, `lock_text` or `correct` and calls the steps
    one by one, to see what each of them changes. The corpus has to keep at least one public
    thesis with a text: with none, the catalog names no texts to keep, and `chunk` and
    `build_index` delete nothing.
    """

    def __init__(
        self, database: DatabaseConfig, files: Path, theses: Sequence[FakeThesis] = TOPIC_THESES
    ) -> None:
        self.database = database
        self.fake = FakeDspace(theses)
        self._files = files

    def synchronize(self, *, full: bool = True) -> None:
        """Bring the catalog in step with `fake`, as `explorer-batch sync` does.

        The default full harvest sees a withdrawal and a lock too, which keep the datestamp
        of the record.
        """
        _synchronize(self.database, self.fake, full=full)

    def chunk(self) -> None:
        """Store and delete texts and chunks as the catalog lists them, as `extract` does."""
        _extract_and_chunk(self.database, self.fake, self._files)

    def build_index(self) -> None:
        """Bring the build of `CORPUS_INDEX` in step with the chunks, as `index build` does."""
        builder = dense.FACTORY.create(CORPUS_INDEX.params, "the synthetic corpus")
        registry = Registry()
        registry.add(EMBEDDING, FAKE_ENCODER.name, fake_encoder.FACTORY)
        encoders = EncoderCache(registry, "cpu")
        with connect(self.database, TEST_PASSWORD) as connection:
            build_id = find_or_start_build(connection, CORPUS_INDEX)
            changes = builder.find_changes(connection, build_id)
            encoder = encoders.get(builder.encoder)
            builder.build(connection, build_id, changes, encoder, lambda: False, Counter())

    def update(self) -> None:
        """Run a full synchronization, the extraction with the chunking and the index build."""
        self.synchronize()
        self.chunk()
        self.build_index()


def _synchronize(database: DatabaseConfig, fake: FakeDspace, *, full: bool) -> None:
    with (
        connect(database, TEST_PASSWORD) as connection,
        DspaceClient(fake.config(), fake.transport()) as client,
    ):
        run = start_run(connection, "sync")
        synchronize(connection, client, run, lambda: False, Counter(), full=full)
        finish_run(connection, run, Outcome.DONE, {})


def _extract_and_chunk(database: DatabaseConfig, fake: FakeDspace, files: Path) -> None:
    storage = TextStorage(files)
    with (
        connect(database, TEST_PASSWORD) as connection,
        DspaceClient(fake.config(), fake.transport()) as client,
    ):
        texts = list_body_texts(connection)
        extract_texts(client, storage, texts, lambda: False, Counter())
        chunk_texts(connection, CORPUS_CHUNKING, storage, texts, lambda: False, Counter())
