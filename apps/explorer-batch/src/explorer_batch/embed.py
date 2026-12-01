"""The group `explorer-batch embed`: embedding the chunks of an index spec in a job.

`embed export` writes the chunks of a dense index spec into shards in a run folder, which
is then copied to the cluster. `embed run` embeds the shards there in a job, without the
database and without the deployment configuration.
"""

import os
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal

import typer

from explorer.cluster_jobs.embedding import embed_shards, find_origin
from explorer.cluster_jobs.export import export_chunks
from explorer.cluster_jobs.shards import INPUT, read_export_manifest
from explorer.deployment import Deployment, LoggingConfig
from explorer.domain import ConfigurationError
from explorer.indexes.builders import INDEX_BUILDER
from explorer.indexes.dense import DenseParams
from explorer.indexes.specs import load_index_spec
from explorer.models.embedding import EMBEDDING, EncoderCache
from explorer.registrations import builtin_registry
from explorer.stopping import EXIT_LATER, StopFlag, stop_on_signals
from explorer_batch.batch import batch_run

# BGE-M3 embedded about 520 chunks of theses a second on an L40S in a probe on 2026-11-29,
# so a shard takes about 10 s, and a job that stops loses little.
_SHARD_SIZE = 5000
_RANGE = re.compile(r"(\d+)(?:-(\d+))?")


def build_embed_app(
    start_command: Callable[[typer.Context], Deployment],
    configure_logging: Callable[[LoggingConfig], None],
) -> typer.Typer:
    """Return the group `embed`, whose commands set up logging with the program's functions.

    `export` loads the deployment with `start_command`. `run` has no deployment and passes
    the default settings of logging to `configure_logging`.
    """
    # A pretty traceback lists local variables, among them secrets and texts of theses.
    app = typer.Typer(
        no_args_is_help=True,
        pretty_exceptions_enable=False,
        help="Embedding the chunks of an index spec in a job on the cluster.",
    )

    @app.command("export")
    def export(
        ctx: typer.Context,
        spec: Annotated[Path, typer.Argument(help="The file of a dense index spec.")],
        run_folder: Annotated[
            Path, typer.Argument(help="The folder of the run, which has no in/ yet.")
        ],
        shard_size: Annotated[
            int, typer.Option(min=1, help="The number of chunks in a shard.")
        ] = _SHARD_SIZE,
    ) -> None:
        """Write the chunks of the spec in scope into shards for an embedding job."""
        deployment = start_command(ctx)
        params = load_dense_params(spec)
        scope = deployment.read_scope()
        with batch_run(deployment, "embed export") as run:
            run.finished = export_chunks(
                run.connection,
                params.chunking,
                params.encoder.spec,
                scope,
                run_folder,
                shard_size,
                run.stop.is_set,
                run.counts,
            )

    @app.command("run")
    def run(
        run_folder: Annotated[
            Path, typer.Argument(help="The folder of the run, with the export in in/.")
        ],
        shards: Annotated[
            str | None,
            typer.Option(help="The shards to embed, such as 0-99 or 7. All by default."),
        ] = None,
        device: Annotated[
            Literal["cpu", "cuda"], typer.Option(help="Where the encoder computes.")
        ] = "cuda",
    ) -> None:
        """Embed the shards of the export into out/ of the run folder, without a database."""
        configure_logging(LoggingConfig())
        stop = StopFlag()
        counts: Counter[str] = Counter()
        # Before the model loads, which takes about a minute on the cluster, so that
        # a signal then also ends the run with 75.
        with stop_on_signals(stop):
            requested = parse_shard_range(shards)
            manifest = read_export_manifest(run_folder / INPUT)
            numbers = range(len(manifest.shards)) if requested is None else requested
            encoder = EncoderCache(builtin_registry(), device).get(manifest.encoder)
            origin = find_origin(os.environ)
            finished = embed_shards(
                run_folder, manifest, numbers, encoder, origin, stop.is_set, counts
            )
        counted = ", ".join(f"{name} {count}" for name, count in sorted(counts.items()))
        typer.echo(f"embed run: {'done' if finished else 'stopped'}, {counted}")
        if not finished:
            typer.echo("stopped before the end, run the command again to continue", err=True)
            raise typer.Exit(EXIT_LATER)

    return app


def parse_shard_range(text: str | None) -> range | None:
    """Return the shards that `--shards` names, or None when it names none.

    For example, `3-5` gives `range(3, 6)` and `7` gives `range(7, 8)`. `embed_shards`
    checks that the shards exist.

    Raises:
        typer.BadParameter: The text is no number or range of numbers, or its end comes
            before its start.
    """
    if text is None:
        return None
    match = _RANGE.fullmatch(text.strip())
    if match is None:
        raise typer.BadParameter(f"{text!r} is no shard or range of shards such as 0-99")
    first = int(match[1])
    last = first if match[2] is None else int(match[2])
    if last < first:
        raise typer.BadParameter(f"{text!r} ends before it starts")
    return range(first, last + 1)


def load_dense_params(path: Path) -> DenseParams:
    """Return the parameters of the dense index spec in `path`, its encoder checked.

    The encoder is checked here, because the job on the cluster would find a mistake in it
    only after the copy and the wait in the queue. Checking the parameters of BGE-M3 needs
    no torch.

    Raises:
        ConfigurationError: The spec is invalid, its builder embeds no chunks, or the
            registry has no such encoder or refuses its parameters.
    """
    spec = load_index_spec(path)
    registry = builtin_registry()
    params = registry.get(INDEX_BUILDER, spec.builder).load().check(spec.params, str(path))
    if not isinstance(params, DenseParams):
        raise ConfigurationError(f"{path}: {spec.builder} embeds no chunks, use a dense spec")
    encoder = params.encoder.spec
    registry.get(EMBEDDING, encoder.name).load().check(encoder.params, str(path))
    return params
