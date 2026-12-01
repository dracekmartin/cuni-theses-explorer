"""Golden runs: the TREC run of every setup over the synthetic corpus, kept in the repository.

A golden run searches `GOLDEN_QUERIES` with a setup file over the dense build of
`explorer.testing.corpus.SyntheticCorpus` in PostgreSQL, and `evaluate_setup` writes the
TREC run as for the evaluation. The build is searched exactly, without HNSW, so the same
code gives the same ranking on every run. The build of the corpus stands in for every index
spec that the setup names, with the fake encoder in place of the model. A test compares
each golden run with the stored one, so a change of code that changes a ranking shows.

Next to each stored run `apps/explorer-eval/golden/<setup>.run`, the file `<setup>.steps`
lists the versioned names of the steps of the setup, one per line. A refresh stores a run
with another order of theses only for a setup without a stored run, or when these names
changed, as a new version of a step in the registry changes them.
"""

import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from explorer.config import load_toml
from explorer.db.connection import DatabaseConfig, open_pool
from explorer.domain import ConfigurationError
from explorer.indexes import dense
from explorer.indexes.current import CurrentBuilds
from explorer.models.embedding import EncoderCache
from explorer.registrations import builtin_registry
from explorer.search.pipeline import SetupFile
from explorer.search.platform import PlatformWrapper
from explorer.search.setups import load_setup
from explorer.search.visibility import build_access_lookup
from explorer.testing.corpus import CORPUS_INDEX, SyntheticCorpus
from explorer.testing.database import TEST_PASSWORD, create_template, drop_database, unique_name
from explorer_eval.runs import EvalQuery, RunFiles, evaluate_setup
from explorer_eval.verdicts import SETUPS

# Relative to the root of the repository.
GOLDEN = Path("apps/explorer-eval/golden")
# The largest difference of a score between two runs that still counts as no change.
SCORE_TOLERANCE = 1e-4

GOLDEN_QUERIES = (
    EvalQuery("golden-01-cs", "ukládání sluneční energie do baterií"),
    EvalQuery("golden-02-cs", "strategické videohry ve výuce dějepisu"),
    EvalQuery("golden-03-en", "neural networks for medical images"),
    EvalQuery("golden-04-cs", "dějiny pivovarnictví v jižních Čechách"),
    EvalQuery("golden-05-en", "storing solar energy in batteries"),
    EvalQuery("golden-06-cs", "hráči plánují tahy dopředu"),
    EvalQuery("golden-07-none", "XQ-2026"),
    EvalQuery("golden-08-cs", "pivo"),
)
"""Synthetic queries over the four theses of the corpus in Czech and in English.

The English one about solar energy has no word in common with its Czech thesis, and the
last but one is a code without a language.
"""


@dataclass(frozen=True, slots=True)
class GoldenRun:
    """The TREC run of one setup over `GOLDEN_QUERIES`, and the steps that made it."""

    run: str
    # The versioned names of the steps of the setup, sorted, such as `aggregate.best.v1`.
    steps: tuple[str, ...]


class CorpusBuilds:
    """The current builds of a test database, which answer every index spec with the corpus."""

    def __init__(self, builds: CurrentBuilds) -> None:
        self._builds = builds

    def find_dense_index(self, name: str) -> dense.DenseIndex:
        del name
        return self._builds.find_dense_index(CORPUS_INDEX.name)


def build_golden_run(database: DatabaseConfig, setup: Path) -> GoldenRun:
    """Return the golden run of the setup file `setup` over the corpus in the test `database`.

    Raises:
        ConfigurationError: The setup file is wrong, or the database holds no build of the
            synthetic corpus.
    """
    registry = builtin_registry()
    with (
        open_pool(database, TEST_PASSWORD) as pool,
        tempfile.TemporaryDirectory() as folder,
    ):
        # Exact search compares the query with every entry, so the ranking repeats, which
        # HNSW does not promise.
        builds = CorpusBuilds(CurrentBuilds(pool, registry, exact=True))
        loaded = load_setup(setup, registry, builds, EncoderCache(registry, "cpu"))
        platform = PlatformWrapper(loaded, build_access_lookup(pool))
        files = RunFiles.for_setup(Path(folder), "v1", loaded.name)
        evaluate_setup(platform, GOLDEN_QUERIES, files, lambda: False)
        run = files.run.read_text(encoding="utf-8")
    steps = tuple(sorted(table.type for table in load_toml(setup, SetupFile).steps))
    return GoldenRun(run, steps)


def read_golden_run(folder: Path, setup: str) -> GoldenRun | None:
    """Return the golden run of `setup` stored in `folder`, or None when it has none.

    Raises:
        ConfigurationError: Only one of the files `<setup>.run` and `<setup>.steps` exists,
            so a refresh cannot tell whether the steps changed.
    """
    run, steps = folder / f"{setup}.run", folder / f"{setup}.steps"
    if not run.exists() and not steps.exists():
        return None
    if not run.exists() or not steps.exists():
        raise ConfigurationError(
            f"{folder / setup}: the golden run needs both {setup}.run and {setup}.steps"
        )
    names = tuple(line for line in steps.read_text(encoding="utf-8").splitlines() if line)
    return GoldenRun(run.read_text(encoding="utf-8"), names)


def write_golden_run(folder: Path, setup: str, golden: GoldenRun) -> None:
    """Store `golden` as the golden run of `setup` in `folder`, with LF line breaks."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{setup}.run").write_text(golden.run, encoding="utf-8", newline="\n")
    steps = "".join(f"{name}\n" for name in golden.steps)
    (folder / f"{setup}.steps").write_text(steps, encoding="utf-8", newline="\n")


def find_differences(stored: str, current: str) -> tuple[str, ...]:
    """Return one line for each query whose order of theses or scores differ in two runs.

    The order has to be the same, and a score may differ by `SCORE_TOLERANCE`. For example,
    a query whose two theses swapped places gives
    `golden-01-cs: fake-0001, fake-0002 became fake-0002, fake-0001`.
    """
    before, after = _rankings(stored), _rankings(current)
    differences: list[str] = []
    for query in sorted(before.keys() | after.keys()):
        old, new = before.get(query, ()), after.get(query, ())
        old_ids, new_ids = [thesis for thesis, _ in old], [thesis for thesis, _ in new]
        if old_ids != new_ids:
            differences.append(f"{query}: {', '.join(old_ids)} became {', '.join(new_ids)}")
        elif any(abs(a - b) > SCORE_TOLERANCE for (_, a), (_, b) in zip(old, new, strict=True)):
            differences.append(f"{query}: the scores moved by more than {SCORE_TOLERANCE}")
    return tuple(differences)


def has_same_order(stored: str, current: str) -> bool:
    """Return whether two runs rank the same theses in the same order for every query."""
    before, after = _rankings(stored), _rankings(current)
    return {q: [t for t, _ in r] for q, r in before.items()} == {
        q: [t for t, _ in r] for q, r in after.items()
    }


def find_refusal(setup: str, stored: GoldenRun | None, current: GoldenRun) -> str | None:
    """Return why `current` may not replace the stored golden run of `setup`, or None.

    A setup without a stored run gets its first one, and a run with the order of the stored
    one replaces it, so that changed scores are kept too. A run with another order replaces
    it only when the versioned names of the steps changed.
    """
    if stored is None or has_same_order(stored.run, current.run) or stored.steps != current.steps:
        return None
    differences = "; ".join(find_differences(stored.run, current.run))
    return (
        f"{setup}: the ranking changed, but no step of the setup got a new versioned name in"
        f" the registry, such as aggregate.best.v2: {differences}"
    )


def refresh_golden_runs(root: Path) -> tuple[str, ...]:
    """Build the golden run of every setup in `config/setups/` and store those allowed.

    The synthetic corpus goes into a new database of test-db, which is dropped afterwards.
    Every run is built before the first one is stored, so a wrong setup file stores none.
    The golden runs of setups that no longer exist are deleted. The result holds one
    refusal of `find_refusal` for each setup whose stored run stays.

    Raises:
        ConfigurationError: A setup file is wrong, or a stored golden run lacks one of its
            two files.
        Unavailable: test-db does not run.
    """
    setups = {path.stem: path for path in sorted((root / SETUPS).glob("*.toml"))}
    name = unique_name("golden")
    database = create_template(name)
    try:
        with tempfile.TemporaryDirectory() as files:
            SyntheticCorpus(database, Path(files)).update()
        current = {setup: build_golden_run(database, path) for setup, path in setups.items()}
    finally:
        drop_database(name)
    folder = root / GOLDEN
    refusals: list[str] = []
    for setup, golden in current.items():
        refusal = find_refusal(setup, read_golden_run(folder, setup), golden)
        if refusal is None:
            write_golden_run(folder, setup, golden)
        else:
            refusals.append(refusal)
    for stale in [*folder.glob("*.run"), *folder.glob("*.steps")]:
        if stale.stem not in setups:
            stale.unlink()
    return tuple(refusals)


def _rankings(run: str) -> Mapping[str, Sequence[tuple[str, float]]]:
    rows: dict[str, list[tuple[int, str, float]]] = {}
    for line in run.splitlines():
        if line.strip():
            query, _, thesis, rank, score, _ = line.split()
            rows.setdefault(query, []).append((int(rank), thesis, float(score)))
    return {query: [(t, s) for _, t, s in sorted(ranked)] for query, ranked in rows.items()}
