"""The commands of explorer-eval, which run setups over the evaluation set and compare runs.

`create_app` takes the function that opens a setup, so the commands never load a setup,
a model or an index themselves. The tests give them a platform over the fake index.
"""

from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import typer

from explorer.domain import ConfigurationError
from explorer.search.platform import PlatformWrapper
from explorer.stopping import EXIT_LATER, StopFlag, stop_on_signals
from explorer_eval.comparison import Comparison, compare_results, score_results
from explorer_eval.runs import RunFiles, evaluate_setup, read_queries
from explorer_eval.verdicts import (
    ModelRevision,
    build_verdict_path,
    check_verdicts,
    list_verdict_files,
    write_verdict,
)


@dataclass(frozen=True, slots=True)
class OpenSetup:
    """A setup that is ready to search, with the model of each of its index builds."""

    platform: PlatformWrapper
    # One for each index spec that the setup searches, by its name, as the manifest of the
    # build names the model.
    models: Mapping[str, ModelRevision]


type SetupOpener = Callable[[str], AbstractContextManager[OpenSetup]]
"""Opens the setup with the given name for the length of a block."""

_SETUP = Annotated[str, typer.Option(help="The name of a setup in config/setups/.")]
_VERSION = Annotated[
    str, typer.Option(help="The version of the evaluation set, such as v1 or v2/dev.")
]


def create_app(open_setup: SetupOpener, root: Path) -> typer.Typer:
    """Return the commands, which search with `open_setup` and read and write under `root`.

    `root` is the root of the repository, with the evaluation set in `eval/`.
    """
    # A pretty traceback lists local variables, among them secrets and texts of theses.
    app = typer.Typer(no_args_is_help=True, add_completion=False, pretty_exceptions_enable=False)
    setups_app = typer.Typer(no_args_is_help=True, help="Regressions of setups and their verdicts.")
    app.add_typer(setups_app, name="setups")

    @app.callback()
    def start() -> None:
        """Run search setups over the evaluation set."""

    def run_to_the_end(setup: str, eval_version: str) -> tuple[RunFiles, OpenSetup]:
        _check_root(root)
        files = RunFiles.for_setup(root, eval_version, setup)
        queries = read_queries(files.queries)
        stop = StopFlag()
        # The handlers come first, so a signal while a model loads also ends with 75.
        with stop_on_signals(stop), open_setup(setup) as opened:
            finished = evaluate_setup(opened.platform, queries, files, stop.is_set)
        if not finished:
            typer.echo("stopped before the last query, run the command again to continue", err=True)
            raise typer.Exit(EXIT_LATER)
        return files, opened

    @app.command("run")
    def run(setup: _SETUP, eval_version: _VERSION) -> None:
        """Search each query of the evaluation set with a setup, write the run and the results.

        SIGTERM or Ctrl+C before the last query ends the command with 75, and the same command
        then continues the run.
        """
        files, _ = run_to_the_end(setup, eval_version)
        typer.echo(f"wrote {files.run} and {files.results}")

    @app.command("compare")
    def compare(
        baseline: Annotated[
            Path,
            typer.Argument(
                help="The results file of the baseline, such as"
                " experiments/05-search-v1/results/bge-m3-semantic.json."
            ),
        ],
        candidate: Annotated[
            Path, typer.Argument(help="The results file that is compared with the baseline.")
        ],
        eval_version: Annotated[
            str, typer.Option(help="The version that eval/score.py scored both files for.")
        ],
    ) -> None:
        """Compare the runs of two scored results files by the criteria of a regression.

        Prints each criterion and exits with 1 when one fails, so it also tells whether two
        builds of one index spec rank alike.
        """
        _check_root(root)
        comparison = compare_results(root, eval_version, baseline, candidate)
        _echo_criteria(comparison)
        if not comparison.passed:
            raise typer.Exit(1)

    @setups_app.command("regression")
    def regression(
        setup: _SETUP,
        eval_version: _VERSION,
        baseline: Annotated[
            Path,
            typer.Option(
                help="The scored results file of the baseline under the root of the repository,"
                " such as experiments/05-search-v1/results/bge-m3-semantic.json."
            ),
        ],
    ) -> None:
        """Run a setup, score it, compare it with a baseline and write its verdict.

        The verdict goes next to the setup file, also when a criterion fails, and the command
        then exits with 1. SIGTERM or Ctrl+C before the last query ends it with 75, like run.
        """
        # The verdict is committed, so it names the baseline from the root, not this computer.
        baseline = _relative_to_root(root, baseline)
        files, opened = run_to_the_end(setup, eval_version)
        searched = set(opened.platform.setup.searcher.indexes)
        if set(opened.models) != searched:
            raise ConfigurationError(
                f"the setup searches the index specs {sorted(searched)}, but the models of"
                f" {sorted(opened.models)} came with it"
            )
        candidate = files.results.relative_to(root)
        score_results(root, eval_version, candidate)
        comparison = compare_results(root, eval_version, baseline, candidate)
        write_verdict(root, setup, comparison, (baseline, candidate), opened.models)
        typer.echo(f"wrote {build_verdict_path(root, setup)}")
        _echo_criteria(comparison)
        if not comparison.passed:
            raise typer.Exit(1)

    @setups_app.command("check")
    def check() -> None:
        """Check that each verdict passed and still matches its setup file and index specs.

        Exits with 1 when one does not and prints the command that runs its regression again.
        """
        _check_root(root)
        problems = check_verdicts(root)
        for problem in problems:
            typer.echo(problem, err=True)
        if problems:
            raise typer.Exit(1)
        checked = len(list_verdict_files(root))
        typer.echo(f"{checked} verdicts passed and match their setups")

    return app


def _check_root(root: Path) -> None:
    if not (root / "eval").is_dir():
        raise typer.BadParameter(
            f"{root.resolve()} has no folder eval, it is not the root of the repository"
        )


def _relative_to_root(root: Path, path: Path) -> Path:
    if not path.is_absolute():
        return path
    try:
        return path.resolve().relative_to(root.resolve())
    except ValueError:
        raise typer.BadParameter(f"{path} is not under the root of the repository") from None


def _echo_criteria(comparison: Comparison) -> None:
    for criterion in comparison.criteria:
        value = "none" if criterion.value is None else f"{criterion.value:.6g}"
        queries = "" if criterion.queries is None else f" over {criterion.queries} queries"
        verdict = "pass" if criterion.passed else "FAIL"
        typer.echo(f"{criterion.name}: {value}{queries} {verdict}")
    typer.echo("the runs rank alike" if comparison.passed else "a criterion failed")
