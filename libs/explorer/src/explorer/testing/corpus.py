"""A synthetic corpus in a test database: theses of a fake DSpace with their texts and chunks.

`fill_chunks` calls the same library functions as `explorer-batch sync`, `extract` and
`chunk`, without the commands, so a test of an index builder starts from the state that
those commands leave.
"""

from collections import Counter
from dataclasses import replace
from pathlib import Path

from explorer.catalog.runs import Outcome, finish_run, start_run
from explorer.catalog.sync import synchronize
from explorer.catalog.texts import list_body_texts
from explorer.db.connection import DatabaseConfig, connect
from explorer.domain import Language
from explorer.harvest.dspace import DspaceClient
from explorer.testing.database import TEST_PASSWORD
from explorer.testing.fake_dspace import FakeDspace, FakeThesis, fake_thesis
from explorer.texts.chunker import chunk_texts
from explorer.texts.chunking import ChunkingConfig
from explorer.texts.extractor import extract_texts
from explorer.texts.storage import TextStorage

CORPUS_CHUNKING = ChunkingConfig(name="corpus", max_chars=100, languages=(Language.CS,))
"""A chunking with short chunks, so that the text of one synthetic thesis gives several."""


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
    storage = TextStorage(files)
    with (
        connect(database, TEST_PASSWORD) as connection,
        DspaceClient(fake.config(), fake.transport()) as client,
    ):
        run = start_run(connection, "sync")
        synchronize(connection, client, run, lambda: False, Counter(), full=full)
        finish_run(connection, run, Outcome.DONE, {})
        texts = list_body_texts(connection)
        extract_texts(client, storage, texts, lambda: False, Counter())
        chunk_texts(connection, CORPUS_CHUNKING, storage, texts, lambda: False, Counter())
