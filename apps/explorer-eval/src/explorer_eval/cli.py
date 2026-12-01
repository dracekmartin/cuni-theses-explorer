"""The commands of explorer-eval, which run setups over the evaluation set and compare runs.

`create_app` takes the function that opens the platform wrapper of a setup, so the commands
never load a setup, a model or an index themselves. The tests give them a platform over the
fake index.
"""

from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Annotated

import typer

from explorer.search.platform import PlatformWrapper
from explorer.stopping import EXIT_LATER, StopFlag, stop_on_signals
from explorer_eval.comparison import compare_results
from explorer_eval.runs import RunFiles, evaluate_setup, read_queries

type PlatformOpener = Callable[[str], AbstractContextManager[PlatformWrapper]]
"""Opens the platform wrapper of the setup with the given name for the length of a block."""


def create_app(open_platform: PlatformOpener, root: Path) -> typer.Typer:
    """Return the commands, which search with `open_platform` and read and write under `root`.

    `root` is the root of the repository, with the evaluation set in `eval/`.
    """
    # A pretty traceback lists local variables, among them secrets and texts of theses.
    app = typer.Typer(no_args_is_help=True, add_completion=False, pretty_exceptions_enable=False)

    @app.callback()
    def start() -> None:
        """Run search setups over the evaluation set."""

    @app.command("run")
    def run(
        setup: Annotated[str, typer.Option(help="The name of a setup in config/setups/.")],
        eval_version: Annotated[
            str, typer.Option(help="The version of the evaluation set, such as v1 or v2/dev.")
        ],
    ) -> None:
        """Search each query of the evaluation set with a setup, write the run and the results.

        SIGTERM or Ctrl+C before the last query ends the command with 75, and the same command
        then continues the run.
        """
        _check_root(root)
        files = RunFiles.for_setup(root, eval_version, setup)
        queries = read_queries(files.queries)
        stop = StopFlag()
        # The handlers come first, so a signal while a model loads also ends with 75.
        with stop_on_signals(stop), open_platform(setup) as platform:
            finished = evaluate_setup(platform, queries, files, stop.is_set)
        if not finished:
            typer.echo("stopped before the last query, run the command again to continue", err=True)
            raise typer.Exit(EXIT_LATER)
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
        for criterion in comparison.criteria:
            value = "none" if criterion.value is None else f"{criterion.value:.6g}"
            queries = "" if criterion.queries is None else f" over {criterion.queries} queries"
            verdict = "pass" if criterion.passed else "FAIL"
            typer.echo(f"{criterion.name}: {value}{queries} {verdict}")
        typer.echo("the runs rank alike" if comparison.passed else "a criterion failed")
        if not comparison.passed:
            raise typer.Exit(1)

    return app


def _check_root(root: Path) -> None:
    if not (root / "eval").is_dir():
        raise typer.BadParameter(
            f"{root.resolve()} has no folder eval, it is not the root of the repository"
        )
