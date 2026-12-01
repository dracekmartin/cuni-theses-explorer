"""`load_setup`, which builds the searcher, encoders, detector and fingerprint of a setup.

The fingerprint records what a result came from: the settings of the searcher and of the
language detector of the queries with their defaults, and the id and revision of each index
build that the searcher reads when the setup loads. A setup loaded after a new build of an
index spec, or after a run that changed the entries of a build, therefore has a new
fingerprint, and a renamed setup keeps the old one.
"""

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from explorer.config import load_toml
from explorer.domain import ConfigurationError
from explorer.indexes.builds import IndexBuild
from explorer.models.embedding import EMBEDDING, EmbeddingProvider, EncoderCache
from explorer.models.reference import check_reference_outputs
from explorer.registry import Registry
from explorer.search.builds import CurrentBuilds
from explorer.search.pipeline import PipelineSearcher, SetupFile
from explorer.search.searcher import Searcher
from explorer.search.steps import STEP
from explorer.texts.languages import LANGUAGE, LanguageDetector


@dataclass(frozen=True, slots=True)
class LoadedSetup:
    """A searcher built from a setup file, with what the analysis of its queries needs."""

    name: str
    searcher: Searcher
    # The encoders that embed queries for the searcher, by `EncoderSpec.key`.
    encoders: Mapping[str, EmbeddingProvider]
    language_detector: LanguageDetector
    fingerprint: str
    # The names of the parts that the registry marks as fake, such as `embed.fake-hash.v1`:
    # steps, the detector and the encoders of the indexes. With them the program
    # `explorer-api` can refuse to serve a setup with a fake model.
    fake_parts: frozenset[str]


def load_setup(
    path: Path, registry: Registry, builds: CurrentBuilds, encoders: EncoderCache
) -> LoadedSetup:
    """Return the setup in the file `path` with its searcher, encoders, detector and fingerprint.

    The searcher keeps the builds that were current when it loaded. A newer build reaches
    it only when the setup loads again, under a new fingerprint. A run of the builder on one
    of those builds changes the entries that the searcher reads at once, and its revision
    reaches the fingerprint when the setup loads again. `encoders` creates each
    encoder once, so setups whose indexes name the same encoder with the same parameters
    share one instance. The encoder of each index has to give the reference outputs of its
    build, so a query is never embedded by another model than the chunks. `fake_parts` of
    the result names the parts that the registry marks as fake.

    Raises:
        ConfigurationError: The file cannot be read or does not fit `SetupFile`, its `name`
            differs from the name of the file, the searcher refuses it, the encoder of an
            index is unknown, has wrong parameters or does not give the reference outputs of
            the build, or the language detector is unknown or has wrong parameters.
    """
    setup = load_toml(path, SetupFile)
    if setup.name != path.stem:
        raise ConfigurationError(f"{path}: the name {setup.name!r} differs from the file name")
    table = setup.query_language
    try:
        # Before the encoders, so a wrong detector does not wait for a model to load.
        factory = registry.get(LANGUAGE, table.type).load()
        checked = factory.check(table.params, "[query_language]")
        detector = factory.create(table.params, "[query_language]")
        searcher = PipelineSearcher(setup, registry, builds)
        built: dict[str, EmbeddingProvider] = {}
        for name, index in searcher.indexes.items():
            encoder = encoders.get(index.encoder)
            source = f"the encoder of index {name} at build {index.index_build.build_id}"
            check_reference_outputs(encoder, index.reference_outputs, source)
            built[index.encoder.key] = encoder
    except ConfigurationError as err:
        raise ConfigurationError(f"{path}: {err}") from err
    settings = {
        **searcher.settings,
        "query_language": {"type": table.type, **checked.model_dump(mode="json")},
    }
    used = {name: index.index_build for name, index in searcher.indexes.items()}
    fingerprint = compute_fingerprint(settings, used)
    encoder_names = {index.encoder.name for index in searcher.indexes.values()}
    fake_parts = _find_fake_parts(registry, setup, encoder_names)
    return LoadedSetup(setup.name, searcher, built, detector, fingerprint, fake_parts)


def compute_fingerprint(settings: Mapping[str, object], builds: Mapping[str, IndexBuild]) -> str:
    """Return 16 hexadecimal digits of SHA-256 over `settings` and the id and revision of `builds`.

    The revision changes with every run that changes the entries of a build, and the
    snapshot of the catalog does not describe them, because the chunks lag behind the
    catalog. The JSON under the hash has its keys sorted, so the order of the mappings does
    not change the fingerprint. The name of the setup stays out, because a setup renamed
    without other changes gives the same results.
    """
    content = {
        "settings": settings,
        "indexes": {
            name: {"build": build.build_id, "revision": build.revision}
            for name, build in builds.items()
        },
    }
    text = json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _find_fake_parts(
    registry: Registry, setup: SetupFile, encoder_names: Iterable[str]
) -> frozenset[str]:
    fakes = {table.type for table in setup.steps if registry.get(STEP, table.type).fake}
    if registry.get(LANGUAGE, setup.query_language.type).fake:
        fakes.add(setup.query_language.type)
    fakes.update(name for name in encoder_names if registry.get(EMBEDDING, name).fake)
    return frozenset(fakes)
