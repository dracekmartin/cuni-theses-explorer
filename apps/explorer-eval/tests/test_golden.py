import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import CliRunner

from explorer.db.connection import DatabaseConfig
from explorer.domain import ConfigurationError
from explorer.registrations import builtin_registry
from explorer.search.steps import STEP
from explorer.testing.corpus import SyntheticCorpus
from explorer_eval.cli import create_app
from explorer_eval.golden import (
    GOLDEN,
    GoldenRun,
    build_golden_run,
    find_differences,
    find_refusal,
    read_golden_run,
)
from explorer_eval.verdicts import SETUPS, list_setup_files

_REPOSITORY = Path(__file__).parents[3]
_REFRESH = "explorer-eval golden refresh"
_RUN = (
    "golden-01-cs Q0 fake-0001 1 0.900000 s\n"
    "golden-01-cs Q0 fake-0002 2 0.800000 s\n"
    "golden-02-cs Q0 fake-0003 1 0.700000 s\n"
)
_SWAPPED = (
    "golden-01-cs Q0 fake-0002 1 0.900000 s\n"
    "golden-01-cs Q0 fake-0001 2 0.800000 s\n"
    "golden-02-cs Q0 fake-0003 1 0.700000 s\n"
)
_STEPS = ("aggregate.best.v1", "source.dense.v1")


def _setups() -> tuple[Path, ...]:
    return list_setup_files(_REPOSITORY)


@pytest.mark.db
def test_golden_run_of_every_setup_ranks_as_the_stored_one(
    database: DatabaseConfig, tmp_path: Path
) -> None:
    SyntheticCorpus(database, tmp_path / "files").update()
    for path in _setups():
        stored = read_golden_run(_REPOSITORY / GOLDEN, path.stem)
        assert stored is not None, f"{path.stem} has no golden run, run {_REFRESH}"
        current = build_golden_run(database, path)
        assert current.steps == stored.steps, f"the steps of {path.stem} changed, run {_REFRESH}"
        differences = find_differences(stored.run, current.run)
        assert not differences, f"{path.stem}: {'; '.join(differences)}, run {_REFRESH}"


@pytest.mark.parametrize("suffix", [".run", ".steps"])
def test_every_setup_has_a_golden_run_and_every_golden_run_a_setup(suffix: str) -> None:
    setups = {path.stem for path in _setups()}
    stored = {path.stem for path in (_REPOSITORY / GOLDEN).glob(f"*{suffix}")}
    assert stored == setups, f"run {_REFRESH}"


@pytest.mark.parametrize("suffix", [".run", ".steps"])
def test_golden_run_with_one_of_its_two_files_is_a_configuration_error(
    tmp_path: Path, suffix: str
) -> None:
    (tmp_path / f"s{suffix}").write_text("", encoding="utf-8")
    with pytest.raises(ConfigurationError, match=r"needs both s\.run and s\.steps"):
        read_golden_run(tmp_path, "s")


def test_every_step_of_the_registry_is_in_a_golden_run() -> None:
    covered: set[str] = set()
    for path in (_REPOSITORY / GOLDEN).glob("*.steps"):
        covered.update(path.read_text(encoding="utf-8").split())
    assert set(builtin_registry().names(STEP)) <= covered


def test_another_order_without_a_new_step_version_is_refused() -> None:
    refusal = find_refusal("s", GoldenRun(_RUN, _STEPS), GoldenRun(_SWAPPED, _STEPS))
    assert refusal is not None
    assert "golden-01-cs: fake-0001, fake-0002 became fake-0002, fake-0001" in refusal


@pytest.mark.parametrize(
    ("stored", "current"),
    [
        (None, GoldenRun(_SWAPPED, _STEPS)),
        (GoldenRun(_RUN, _STEPS), GoldenRun(_RUN.replace("0.900000", "0.950000"), _STEPS)),
        (
            GoldenRun(_RUN, _STEPS),
            GoldenRun(_SWAPPED, ("aggregate.best.v2", "source.dense.v1")),
        ),
    ],
    ids=["first run", "same order with other scores", "new version of a step"],
)
def test_golden_run_may_replace_the_stored_one(
    stored: GoldenRun | None, current: GoldenRun
) -> None:
    assert find_refusal("s", stored, current) is None


def test_scores_further_apart_than_the_tolerance_are_a_difference() -> None:
    moved = _RUN.replace("0.700000", "0.700200")
    assert find_differences(_RUN, moved) == ("golden-02-cs: the scores moved by more than 0.0001",)
    assert find_differences(_RUN, _RUN.replace("0.700000", "0.700050")) == ()


@pytest.mark.db
def test_refresh_writes_new_runs_deletes_stale_ones_and_keeps_a_changed_ranking(
    new_root: Callable[[str], Path],
) -> None:
    root = new_root("repository")
    shutil.copytree(_REPOSITORY / SETUPS, root / SETUPS)
    shutil.copytree(_REPOSITORY / "config" / "index-specs", root / "config" / "index-specs")
    app = create_app(lambda name, config: pytest.fail(f"refresh opened {name} of {config}"), root)
    (root / GOLDEN).mkdir(parents=True)
    for suffix in (".run", ".steps"):
        (root / GOLDEN / f"removed-setup{suffix}").write_text("", encoding="utf-8")
    result = CliRunner().invoke(app, ["golden", "refresh"])
    assert result.exit_code == 0, result.output
    assert sorted(path.name for path in (root / GOLDEN).iterdir()) == [
        "bge-m3-dense.run",
        "bge-m3-dense.steps",
    ]
    stored = read_golden_run(root / GOLDEN, "bge-m3-dense")
    assert stored is not None
    lines = stored.run.splitlines()
    # The first two theses of a query swap places, as a change of code could make them.
    swapped = [lines[1].replace(" 2 ", " 1 "), lines[0].replace(" 1 ", " 2 "), *lines[2:]]
    tampered = "".join(f"{line}\n" for line in swapped)
    (root / GOLDEN / "bge-m3-dense.run").write_text(tampered, encoding="utf-8")
    result = CliRunner().invoke(app, ["golden", "refresh"])
    assert result.exit_code == 1, result.output
    assert "no step of the setup got a new versioned name" in result.output
    assert (root / GOLDEN / "bge-m3-dense.run").read_text(encoding="utf-8") == tampered
