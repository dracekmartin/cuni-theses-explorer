import signal
from collections.abc import Callable, Collection, Generator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path

import typer
from typer.testing import CliRunner

from explorer.domain import ConfigurationError, ThesisAccess, ThesisId
from explorer.search.platform import PlatformWrapper
from explorer.stopping import EXIT_LATER
from explorer.testing.fake_access import FakeAccess
from explorer.testing.fake_index import SAMPLE_CHUNKS
from explorer_eval.cli import create_app

_RUN = ["run", "--setup", "bge-m3-dense", "--eval-version", "v1"]
_PROGRESS = "data/runs/explorer-eval/v1/bge-m3-dense.progress.jsonl"


def _opener(
    platform: PlatformWrapper,
) -> Callable[[str, Path | None], AbstractContextManager[PlatformWrapper]]:
    @contextmanager
    def open_setup(name: str, config: Path | None) -> Generator[PlatformWrapper]:
        assert name == platform.setup.name
        assert config is None
        yield platform

    return open_setup


class _SignalInSecondQuery:
    """The access of the sample theses, which raises SIGINT while the second query runs."""

    def __init__(self) -> None:
        self._access = FakeAccess()
        for chunk in SAMPLE_CHUNKS:
            self._access.set(chunk.thesis_id, version=chunk.version)
        self._calls = 0

    def __call__(self, thesis_ids: Collection[ThesisId]) -> dict[ThesisId, ThesisAccess]:
        self._calls += 1
        if self._calls == 2:
            signal.raise_signal(signal.SIGINT)
        return self._access(thesis_ids)


def test_run_writes_the_run_and_the_results_file(
    platform: PlatformWrapper, new_root: Callable[[str], Path]
) -> None:
    root = new_root("repository")
    result = CliRunner().invoke(create_app(_opener(platform), root), _RUN)
    assert result.exit_code == 0, result.output
    assert (root / "data/runs/explorer-eval/v1/bge-m3-dense.run").is_file()
    assert (root / "results/v1/bge-m3-dense.json").is_file()
    assert not (root / _PROGRESS).exists()


def test_signal_stops_the_run_after_the_query_in_progress_with_75(
    platform: PlatformWrapper, new_root: Callable[[str], Path]
) -> None:
    root = new_root("repository")
    stopped = PlatformWrapper(platform.setup, _SignalInSecondQuery())
    result = CliRunner().invoke(create_app(_opener(stopped), root), _RUN)
    assert result.exit_code == EXIT_LATER, result.output
    # The header and the answers of the first two queries.
    assert len((root / _PROGRESS).read_text(encoding="utf-8").splitlines()) == 3

    result = CliRunner().invoke(create_app(_opener(platform), root), _RUN)
    assert result.exit_code == 0, result.output
    assert not (root / _PROGRESS).exists()


def test_version_outside_the_evaluation_set_is_a_configuration_error(
    platform: PlatformWrapper, new_root: Callable[[str], Path]
) -> None:
    app = create_app(_opener(platform), new_root("repository"))
    result = CliRunner().invoke(app, ["run", "--setup", "bge-m3-dense", "--eval-version", "v1/.."])
    assert isinstance(result.exception, ConfigurationError)


def test_run_outside_the_root_of_the_repository_is_refused(
    platform: PlatformWrapper, tmp_path: Path
) -> None:
    app = create_app(_opener(platform), tmp_path)
    # The exception itself, because typer wraps its message into a box at the terminal width.
    result = CliRunner().invoke(app, _RUN, standalone_mode=False)
    assert isinstance(result.exception, typer.BadParameter)
    assert "root of the repository" in str(result.exception)
