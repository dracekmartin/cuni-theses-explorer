"""The group `explorer-batch embed`: embedding the chunks of an index spec in a job.

`embed export` writes the chunks of a dense index spec of the deployment into shards in
a run folder, which is then copied to the cluster. `embed run` embeds the shards there in
a job, without the database and without the deployment configuration. `index build
--vectors` takes the rule for the index spec of such a run from here, so the export and
the build accept the same specs.
"""

import os
import re
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal

import typer

from explorer.cluster_jobs.embedding import embed_shards, find_origin, split_shards
from explorer.cluster_jobs.export import export_chunks
from explorer.cluster_jobs.shards import INPUT, read_export_manifest
from explorer.cluster_jobs.stored import ChunksOutsideExport, StoredVectors
from explorer.config import validate
from explorer.deployment import Deployment, LoggingConfig
from explorer.domain import ConfigurationError
from explorer.indexes.builders import INDEX_BUILDER
from explorer.indexes.dense import DenseParams
from explorer.indexes.specs import IndexSpec, load_index_spec
from explorer.models.embedding import EMBEDDING, EmbeddingProvider, EncoderCache
from explorer.registrations import builtin_registry
from explorer.stopping import EXIT_LATER, StopFlag, stop_on_signals
from explorer_batch.batch import batch_run, configure_logging, start_command

# BGE-M3 embedded about 520 chunks of theses a second on an L40S in a probe on 2026-11-29,
# so a shard takes about 10 s, and a job that stops loses little.
_SHARD_SIZE = 5000
_RANGE = re.compile(r"(\d+)(?:-(\d+))?")
_PART = re.compile(r"(\d+)/(\d+)")


def build_embed_app() -> typer.Typer:
    """Return the group `embed` of `explorer-batch`.

    `run` has no deployment, so it logs with the default settings of logging.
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
        run_folder: Annotated[
            Path, typer.Argument(help="The folder of the run, which has no in/ yet.")
        ],
        spec: Annotated[
            str | None,
            typer.Option(
                help="The name of the dense index spec to export, needed only when the"
                " deployment names more than one in index_specs."
            ),
        ] = None,
        shard_size: Annotated[
            int, typer.Option(min=1, help="The number of chunks in a shard.")
        ] = _SHARD_SIZE,
    ) -> None:
        """Write the chunks in scope of a dense index spec of the deployment into shards."""
        deployment = start_command(ctx)
        index_spec = find_deployment_spec(deployment, spec)
        scope = deployment.read_scope()
        with batch_run(deployment, "embed export") as run:
            run.finished = export_chunks(
                run.connection,
                index_spec,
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
        part: Annotated[
            str | None,
            typer.Option(
                help="The part of the shards to embed instead of --shards, such as 2/4 for"
                " the second of four parts of about equal size, one for each job on its"
                " own GPU."
            ),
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
            split = parse_part(part)
            if requested is not None and split is not None:
                raise typer.BadParameter("give --shards or --part, not both")
            manifest = read_export_manifest(run_folder / INPUT)
            if split is not None:
                numbers = pick_part(len(manifest.shards), *split)
            else:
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


def parse_part(text: str | None) -> tuple[int, int] | None:
    """Return the part and the number of parts that `--part` names, or None when it names none.

    For example, `2/4` gives `(2, 4)`. The parts count from 1, like the tasks of a job array
    such as `--array=1-4`.

    Raises:
        typer.BadParameter: The text is no part such as 2/4, or the part is 0 or above the
            number of parts.
    """
    if text is None:
        return None
    match = _PART.fullmatch(text.strip())
    if match is None:
        raise typer.BadParameter(f"{text!r} is no part of the shards such as 2/4")
    part, parts = int(match[1]), int(match[2])
    if not 1 <= part <= parts:
        raise typer.BadParameter(f"{text!r} names no part between 1 and {parts}")
    return part, parts


def pick_part(shards: int, part: int, parts: int) -> range:
    """Return the shards of part `part` of `parts` of an export with `shards` shards.

    The parts count from 1, as in `parse_part`.

    Raises:
        ConfigurationError: The export has fewer shards than parts.
    """
    if parts > shards:
        raise ConfigurationError(f"the export has {shards} shards, fewer than {parts} parts")
    return split_shards(shards, parts)[part - 1]


def find_deployment_spec(deployment: Deployment, name: str | None) -> IndexSpec:
    """Return the dense index spec in `index_specs` of the deployment that `name` picks.

    Vectors from the cluster fill the build of a spec that the deployment names, the same
    build that `index build` without `--vectors` keeps in step with the model of the
    deployment. Without `name` the deployment has to name exactly one dense spec. The
    encoder of the spec is checked as well, so that a mistake of an export shows before the
    copy to the cluster and the wait in the queue, not only when the vectors come back. The
    check reads only the parameters and loads no model, so the export runs on a machine
    without torch.

    Raises:
        ConfigurationError: The deployment names no spec called `name`, or `name` is None
            and the deployment names no dense spec or more than one. The spec embeds no
            chunks, a spec file is invalid, or the registry refuses its builder, its encoder
            or their parameters.
    """
    specs = [load_index_spec(path) for path in deployment.config.index_specs]
    if name is None:
        dense = [spec for spec in specs if _dense_params(spec) is not None]
        if not dense:
            raise ConfigurationError("the deployment names no dense index spec in index_specs")
        if len(dense) > 1:
            names = ", ".join(spec.name for spec in dense)
            raise ConfigurationError(f"pick one of the dense index specs {names} with --spec")
        spec = dense[0]
    else:
        named = [spec for spec in specs if spec.name == name]
        if not named:
            raise ConfigurationError(f"the deployment names no index spec {name} in index_specs")
        spec = named[0]
    params = _dense_params(spec)
    if params is None:
        raise ConfigurationError(f"{spec.builder} embeds no chunks, name a dense index spec")
    encoder = params.encoder.spec
    source = f"index spec {spec.name}"
    builtin_registry().get(EMBEDDING, encoder.name).load().check(encoder.params, source)
    return spec


def find_spec_of_export(deployment: Deployment, exported: IndexSpec) -> IndexSpec:
    """Return the index spec of the deployment that the vectors of an export fill.

    Raises:
        ConfigurationError: As `find_deployment_spec` for the name of `exported`, or the
            file of the spec changed since the export, so the vectors may belong to other
            chunks or to another model.
    """
    spec = find_deployment_spec(deployment, exported.name)
    if spec != exported:
        raise ConfigurationError(
            f"index spec {spec.name} changed since the export, export the chunks again"
        )
    return spec


def build_export_encoder(
    stored: StoredVectors, outside: ChunksOutsideExport, cache: EncoderCache, counts: Counter[str]
) -> tuple[EmbeddingProvider, str | None]:
    """Return the encoder of a build from an export and the origin of the vectors it adds.

    The model of the deployment embeds the chunks that the export does not hold, and
    `counts` gets their number under `texts_embedded_by_the_model`. When the count found
    such chunks, the command prints it and loads the model before the build, so a model
    that gives other vectors than the job stops the command before it adds anything.
    Otherwise the model loads only when a chunk outside the export comes during the build
    anyway, for example when the chunks of a version changed after the count. A run that
    adds no versions gives no origin, so the manifest of the build keeps the one it has.

    Raises:
        ConfigurationError: The registry refuses the encoder of the spec or its parameters,
            or the model gives a reference text of `explorer_models_local` or of the export
            another vector.
        Unavailable: The model cannot be loaded.
    """
    if not outside.versions_to_add:
        return stored.encoder, None
    params = validate(DenseParams, stored.spec.params, f"index spec {stored.spec.name}")
    encoder = stored.encoder.with_model(lambda: cache.get(params.encoder.spec), counts)
    if outside.chunks:
        typer.echo(
            f"{outside.chunks} chunks of the versions to add are not in the export"
            f" ({outside.versions} of {outside.versions_to_add} versions),"
            " the model of the deployment embeds them"
        )
        encoder.model()
    return encoder, stored.origin


def _dense_params(spec: IndexSpec) -> DenseParams | None:
    source = f"index spec {spec.name}"
    params = builtin_registry().get(INDEX_BUILDER, spec.builder).load().check(spec.params, source)
    return params if isinstance(params, DenseParams) else None
