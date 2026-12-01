"""The fake search and a synthetic evaluation set that the tests of explorer-eval run."""

import json
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from explorer.db.connection import DatabaseConfig
from explorer.models.embedding import EncoderCache
from explorer.registrations import builtin_registry
from explorer.search.platform import PlatformWrapper
from explorer.search.setups import load_setup
from explorer.testing.corpus import CORPUS_INDEX, SyntheticCorpus
from explorer.testing.fake_access import FakeAccess
from explorer.testing.fake_index import SAMPLE_CHUNKS, FakeChunk, FakeCurrentBuilds, FakeDenseIndex

REPOSITORY = Path(__file__).parents[3]

type PlatformFactory = Callable[[Sequence[FakeChunk]], PlatformWrapper]
type RootFactory = Callable[[str], Path]

# Queries over the sample chunks of the fake index: two known-item queries in Czech, one in
# English for a Czech thesis, and one topic.
_QUERIES = (
    {
        "id": "ki-0001-about-short-cs",
        "group": "ki-0001-about-short",
        "lang": "cs",
        "type": "about-short",
        "text": "ukládání sluneční energie do baterií",
        "target": "fake-0001",
        "target_lang": "cs",
        "narrative": None,
    },
    {
        "id": "ki-0001-about-short-en",
        "group": "ki-0001-about-short",
        "lang": "en",
        "type": "about-short",
        "text": "storing solar energy in batteries",
        "target": "fake-0001",
        "target_lang": "cs",
        "narrative": None,
    },
    {
        "id": "ki-0002-title-cs",
        "group": "ki-0002-title",
        "lang": "cs",
        "type": "title",
        "text": "Strategická videohra jako nástroj výuky dějepisu",
        "target": "fake-0002",
        "target_lang": "cs",
        "narrative": None,
    },
    {
        "id": "topic-01-cs",
        "group": "topic-01",
        "lang": "cs",
        "type": "topic",
        "text": "dějiny pivovarnictví",
        "target": None,
        "target_lang": None,
        "narrative": "Práce o historii výroby piva.",
    },
)
_QRELS = (
    "ki-0001-about-short-cs 0 fake-0001 2",
    "ki-0001-about-short-en 0 fake-0001 2",
    "ki-0002-title-cs 0 fake-0002 2",
    "topic-01-cs 0 fake-0006 2",
    "topic-01-cs 0 fake-0005 1",
    "topic-01-cs 0 fake-0003 0",
)


@pytest.fixture
def platform_over() -> PlatformFactory:
    """Return a function that makes the platform of `bge-m3-dense` over fake chunks.

    The catalog of the platform knows each thesis of the chunks, public in the version of
    its chunks.
    """

    def build(chunks: Sequence[FakeChunk]) -> PlatformWrapper:
        registry = builtin_registry()
        builds = FakeCurrentBuilds({}, every_name=FakeDenseIndex(chunks))
        path = REPOSITORY / "config" / "setups" / "bge-m3-dense.toml"
        setup = load_setup(path, registry, builds, EncoderCache(registry, "cpu"))
        access = FakeAccess()
        for chunk in chunks:
            access.set(chunk.thesis_id, version=chunk.version)
        return PlatformWrapper(setup, access)

    return build


@pytest.fixture
def platform(platform_over: PlatformFactory) -> PlatformWrapper:
    return platform_over(SAMPLE_CHUNKS)


@pytest.fixture
def new_root(tmp_path: Path) -> RootFactory:
    """Return a function that makes a folder like the root of the repository, with v1.

    The folder `eval/` holds copies of the scripts that score and compare runs, which find
    the evaluation set next to themselves.
    """

    def build(name: str) -> Path:
        root = tmp_path / name
        version = root / "eval" / "v1"
        version.mkdir(parents=True)
        for script in ("compare.py", "compare_runs.py", "metrics.py", "score.py"):
            shutil.copy(REPOSITORY / "eval" / script, root / "eval" / script)
        lines = [json.dumps(query, ensure_ascii=False) for query in _QUERIES]
        (version / "queries.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (version / "qrels.txt").write_text("\n".join(_QRELS) + "\n", encoding="utf-8")
        theses = sorted({chunk.thesis_id for chunk in SAMPLE_CHUNKS})
        (version / "corpus.txt").write_text("\n".join(theses) + "\n", encoding="utf-8")
        return root

    return build


_CORPUS_SETUP = f"""
name = "corpus"
output = "theses"

[steps.chunks]
type = "source.dense.v1"
index = "{CORPUS_INDEX.name}"

[steps.theses]
type = "aggregate.best.v1"
input = "chunks"

[query_language]
type = "language.simplemma.v1"
"""


@pytest.fixture
def corpus_root(database: DatabaseConfig, new_root: RootFactory, tmp_path: Path) -> Path:
    """Return a folder like the root of the repository over a test database.

    The database holds the synthetic corpus with its dense build. The folder holds the
    setup `corpus`, which searches that build, and the deployment `deployment.toml` of the
    database. The password comes from `EXPLORER_DATABASE_PASSWORD`.
    """
    SyntheticCorpus(database, tmp_path / "files").update()
    root = new_root("repository")
    (root / "config" / "setups").mkdir(parents=True)
    (root / "config" / "setups" / "corpus.toml").write_text(_CORPUS_SETUP, encoding="utf-8")
    (root / "deployment.toml").write_text(
        "[database]\n"
        f'host = "{database.host}"\nport = {database.port}\n'
        f'name = "{database.name}"\nuser = "{database.user}"\n'
        f"connect_timeout_seconds = {database.connect_timeout_seconds}\n",
        encoding="utf-8",
    )
    return root
