"""`load_setup`, which turns a setup file into a searcher with its encoders and fingerprint.

The API and the evaluation will load their setups with it, and `PlatformWrapper` runs the
searcher that it returns. A fingerprint is a short hash of the settings of the searcher and
of the builds of its indexes, so every result names what it came from. A renamed setup keeps
its fingerprint.
"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from explorer.config import load_toml
from explorer.domain import ConfigurationError
from explorer.models.embedding import EmbeddingProvider, EncoderCache
from explorer.registry import Registry
from explorer.search.builds import CurrentBuilds, IndexBuild
from explorer.search.pipeline import PipelineSearcher, SetupFile
from explorer.search.searcher import Searcher


@dataclass(frozen=True, slots=True)
class LoadedSetup:
    """A searcher built from a setup file, with the encoders that embed its queries."""

    name: str
    searcher: Searcher
    # By `EncoderSpec.key`, the encoders whose vectors of the query the searcher reads.
    encoders: Mapping[str, EmbeddingProvider]
    fingerprint: str


def load_setup(
    path: Path, registry: Registry, builds: CurrentBuilds, encoders: EncoderCache
) -> LoadedSetup:
    """Return the searcher of a setup file, checked against the registry and the index builds.

    The searcher reads the builds that served its index specs when it loaded. A newer build
    reaches it, under a new fingerprint, when the setup loads again.
    """
    setup = load_toml(path, SetupFile)
    if setup.name != path.stem:
        raise ConfigurationError(f"{path}: the name {setup.name!r} differs from the file name")
    try:
        searcher = PipelineSearcher(setup, registry, builds)
        indexes = searcher.indexes.values()
        built = {index.encoder.key: encoders.get(index.encoder) for index in indexes}
    except ConfigurationError as err:
        raise ConfigurationError(f"{path}: {err}") from err
    used = {name: index.index_build for name, index in searcher.indexes.items()}
    return LoadedSetup(setup.name, searcher, built, compute_fingerprint(searcher.settings, used))


def compute_fingerprint(settings: Mapping[str, object], builds: Mapping[str, IndexBuild]) -> str:
    """Return a hash of the settings of a searcher and the builds of its indexes.

    The name of the setup stays out, because a setup renamed without other changes gives
    the same results.
    """
    content = {
        "settings": settings,
        "indexes": {
            name: {"build": build.build_id, "snapshot": build.snapshot}
            for name, build in builds.items()
        },
    }
    text = json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()[:16]
