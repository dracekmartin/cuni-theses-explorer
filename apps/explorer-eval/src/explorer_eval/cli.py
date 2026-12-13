"""The program explorer-eval, which runs setups over the evaluation set and compares runs.

`create_app` takes the function that opens the platform wrapper of a setup, so the commands
never load a setup, a model or an index themselves. The program gives them
`explorer_eval.platforms.open_platform`, and most tests a platform over the fake index.
"""

import sys
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from explorer.domain import ConfigurationError, Unavailable
from explorer.search.platform import PlatformWrapper
from explorer.stopping import EXIT_CONFIGURATION, EXIT_LATER, StopFlag, stop_on_signals
from explorer_eval.comparison import Comparison, compare_results, score_results
from explorer_eval.golden import GOLDEN, refresh_golden_runs
from explorer_eval.platforms import open_platform
from explorer_eval.runs import RunFiles, evaluate_setup, read_queries
from explorer_eval.verdicts import (
    BuildEncoder,
    build_verdict_path,
    check_verdicts,
    find_build_encoders,
    list_verdict_files,
    write_verdict,
)

type PlatformOpener = Callable[[str, Path | None], AbstractContextManager[PlatformWrapper]]
"""Opens the platform wrapper of a setup, by its name, over a deployment for a block.

The path is the option `--config`, or None without it.
"""

_SETUP = Annotated[str, typer.Option(help="The name of a setup in config/setups/.")]
_VERSION = Annotated[
    str, typer.Option(help="The version of the evaluation set, such as v1 or v2/dev.")
]


def create_app(open_setup: PlatformOpener, root: Path) -> typer.Typer:
    """Return the commands, which search with `open_setup` and read and write under `root`.

    `root` is the root of the repository, with the evaluation set in `eval/`.
    """
    # A pretty traceback lists local variables, among them secrets and texts of theses.
    app = typer.Typer(no_args_is_help=True, add_completion=False, pretty_exceptions_enable=False)
    setups_app = typer.Typer(no_args_is_help=True, help="Regressions of setups and their verdicts.")
    app.add_typer(setups_app, name="setups")
    golden_app = typer.Typer(no_args_is_help=True, help="Golden runs over the synthetic corpus.")
    app.add_typer(golden_app, name="golden")

    @app.callback()
    def start(
        ctx: typer.Context,
        config: Annotated[
            Path | None,
            typer.Option(help="The deployment configuration, otherwise EXPLORER_CONFIG."),
        ] = None,
    ) -> None:
        """Run search setups over the evaluation set."""
        # Opened by the command, so that --help of a command works without a configuration.
        ctx.obj = config

    def run_to_the_end(
        ctx: typer.Context, setup: str, eval_version: str
    ) -> tuple[RunFiles, dict[str, BuildEncoder]]:
        _check_root(root)
        files = RunFiles.for_setup(root, eval_version, setup)
        queries = read_queries(files.queries)
        stop = StopFlag()
        config: Path | None = ctx.find_object(Path)
        # The handlers come first, so a signal while a model loads also ends with 75.
        with stop_on_signals(stop), open_setup(setup, config) as platform:
            finished = evaluate_setup(platform, queries, files, stop.is_set)
            encoders = find_build_encoders(platform.setup)
        if not finished:
            typer.echo("stopped before the last query, run the command again to continue", err=True)
            raise typer.Exit(EXIT_LATER)
        return files, encoders

    @app.command("run")
    def run(ctx: typer.Context, setup: _SETUP, eval_version: _VERSION) -> None:
        """Search each query of the evaluation set with a setup, write the run and the results.

        SIGTERM or Ctrl+C before the last query ends the command with 75, and the same command
        then continues the run.
        """
        files, _ = run_to_the_end(ctx, setup, eval_version)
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
        ctx: typer.Context,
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
        files, encoders = run_to_the_end(ctx, setup, eval_version)
        candidate = files.results.relative_to(root)
        score_results(root, eval_version, candidate)
        comparison = compare_results(root, eval_version, baseline, candidate)
        write_verdict(root, setup, comparison, (baseline, candidate), encoders)
        typer.echo(f"wrote {build_verdict_path(root, setup)}")
        _echo_criteria(comparison)
        if not comparison.passed:
            raise typer.Exit(1)

    @setups_app.command("check")
    def check() -> None:
        """Check that each setup has a verdict that passed and still matches its files.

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

    @golden_app.command("refresh")
    def refresh() -> None:
        """Build the golden run of every setup again and store each one that may replace its own.

        The synthetic corpus goes into a new database of test-db, which has to run. The command
        exits with 1 when the ranking of a setup changed while its steps kept their versioned
        names, and keeps the stored run of that setup. A change of the ranking that no step
        causes is accepted only by deleting both stored files of the setup in the same commit,
        so that the diff shows it.
        """
        _check_root(root)
        refusals = refresh_golden_runs(root)
        for refusal in refusals:
            typer.echo(refusal, err=True)
        if refusals:
            raise typer.Exit(1)
        typer.echo(f"wrote the golden runs to {root / GOLDEN}")

    return app


def main() -> None:
    """Run the program and turn the failures that its caller reacts to into exit codes."""
    app = create_app(open_platform, Path())
    try:
        app()
    except ConfigurationError as err:
        _exit(EXIT_CONFIGURATION, f"configuration error: {err}")
    except Unavailable as err:
        _exit(EXIT_LATER, f"unavailable, run again later: {err}")


def _exit(code: int, message: str) -> NoReturn:
    typer.echo(message, err=True)
    sys.exit(code)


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
        if criterion.interval is not None:
            low, high = criterion.interval
            value += f" (from {low:.6g} to {high:.6g})"
        queries = "" if criterion.queries is None else f" over {criterion.queries} queries"
        verdict = "pass" if criterion.passed else "FAIL"
        typer.echo(f"{criterion.name}: {value}{queries} {verdict}")
    typer.echo("the runs rank alike" if comparison.passed else "a criterion failed")
