"""The group `explorer-batch embed`: the export of chunks for an embedding job on the cluster.

`embed export` writes the chunks of a dense index spec into shards in a run folder, which
is then copied to the cluster.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import typer

from explorer.cluster_jobs.export import export_chunks
from explorer.deployment import Deployment
from explorer.domain import ConfigurationError
from explorer.indexes.builders import INDEX_BUILDER
from explorer.indexes.dense import DenseParams
from explorer.indexes.specs import load_index_spec
from explorer.models.embedding import EMBEDDING
from explorer.registrations import builtin_registry
from explorer_batch.batch import batch_run

# BGE-M3 embedded about 520 chunks of theses a second on an L40S in a probe on 2026-11-29,
# so a shard takes about 10 s, and a job that stops loses little.
_SHARD_SIZE = 5000


def build_embed_app(start_command: Callable[[typer.Context], Deployment]) -> typer.Typer:
    """Return the group `embed`, whose commands load the deployment with `start_command`.

    The program passes its own function, so that these commands set up logging as every
    other command of the program does.
    """
    # A pretty traceback lists local variables, among them secrets and texts of theses.
    app = typer.Typer(
        no_args_is_help=True,
        pretty_exceptions_enable=False,
        help="Chunks for embedding jobs on the cluster.",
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

    return app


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
