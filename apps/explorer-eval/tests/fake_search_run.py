"""Run `explorer-eval run` over the fake search, in a process of its own for a real SIGTERM.

The only argument is a folder like the root of the repository, with the evaluation set v1.
Each query waits a second in the visibility guard, so a signal finds the run in progress.
"""

import sys
import time
from collections.abc import Collection, Generator
from contextlib import contextmanager
from pathlib import Path

from explorer.domain import ThesisAccess, ThesisId
from explorer.models.embedding import EncoderCache
from explorer.registrations import builtin_registry
from explorer.search.platform import PlatformWrapper
from explorer.search.setups import load_setup
from explorer.testing.fake_access import FakeAccess
from explorer.testing.fake_index import SAMPLE_CHUNKS, FakeCurrentBuilds, sample_index
from explorer_eval.cli import OpenSetup, create_app

_SETUP = Path(__file__).parents[3] / "config" / "setups" / "bge-m3-dense.toml"


def main() -> None:
    registry = builtin_registry()
    builds = FakeCurrentBuilds({}, every_name=sample_index())
    setup = load_setup(_SETUP, registry, builds, EncoderCache(registry, "cpu"))
    access = FakeAccess()
    for chunk in SAMPLE_CHUNKS:
        access.set(chunk.thesis_id, version=chunk.version)

    def wait_and_find_access(thesis_ids: Collection[ThesisId]) -> dict[ThesisId, ThesisAccess]:
        time.sleep(1)
        return access(thesis_ids)

    platform = PlatformWrapper(setup, wait_and_find_access)

    @contextmanager
    def open_setup(name: str) -> Generator[OpenSetup]:
        del name
        yield OpenSetup(platform, {})

    app = create_app(open_setup, Path(sys.argv[1]))
    app(["run", "--setup", setup.name, "--eval-version", "v1"], prog_name="explorer-eval")


if __name__ == "__main__":
    main()
