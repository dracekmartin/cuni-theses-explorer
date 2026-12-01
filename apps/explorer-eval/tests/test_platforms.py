import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from explorer.stopping import EXIT_CONFIGURATION, EXIT_LATER
from explorer.testing.corpus import CORPUS_INDEX
from explorer.testing.database import TEST_PASSWORD
from explorer.testing.fake_index import FAKE_ENCODER
from explorer_eval.cli import main
from explorer_eval.platforms import open_platform
from explorer_eval.verdicts import find_build_encoders

pytestmark = pytest.mark.usefixtures("clean_environment")


def _run_program(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> object:
    monkeypatch.setattr(sys, "argv", ["explorer-eval", *arguments])
    with pytest.raises(SystemExit) as caught:
        main()
    return caught.value.code


@pytest.mark.db
def test_platform_searches_the_current_build_of_the_deployment(
    corpus_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(corpus_root)
    monkeypatch.setenv("EXPLORER_DATABASE_PASSWORD", TEST_PASSWORD.get_secret_value())
    with open_platform("corpus", Path("deployment.toml")) as platform:
        found = platform.search("Dějiny pivovarnictví v jižních Čechách", None, 10)
        encoders = find_build_encoders(platform.setup)
    assert found.theses.candidates[0].thesis_id == "fake-0004"
    assert list(encoders) == [CORPUS_INDEX.name]
    assert encoders[CORPUS_INDEX.name].encoder == FAKE_ENCODER.key
    assert len(encoders[CORPUS_INDEX.name].reference_outputs) == 16


@pytest.mark.db
def test_program_runs_a_setup_of_the_deployment_to_the_end(
    corpus_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(corpus_root)
    monkeypatch.setenv("EXPLORER_DATABASE_PASSWORD", TEST_PASSWORD.get_secret_value())
    monkeypatch.setenv("EXPLORER_CONFIG", "deployment.toml")
    assert _run_program(monkeypatch, "run", "--setup", "corpus", "--eval-version", "v1") == 0
    assert (corpus_root / "data/runs/explorer-eval/v1/corpus.run").is_file()
    assert (corpus_root / "results/v1/corpus.json").is_file()


def test_program_without_a_deployment_exits_with_78(
    new_root: Callable[[str], Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(new_root("repository"))
    code = _run_program(monkeypatch, "run", "--setup", "corpus", "--eval-version", "v1")
    assert code == EXIT_CONFIGURATION
    assert "use --config or EXPLORER_CONFIG" in capsys.readouterr().err


def test_database_that_does_not_answer_exits_with_75(
    new_root: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    root = new_root("repository")
    # Nothing listens on port 1, so the connection fails at once.
    (root / "deployment.toml").write_text(
        '[database]\nhost = "127.0.0.1"\nport = 1\nname = "explorer"\nuser = "explorer"\n'
        "connect_timeout_seconds = 1\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(root)
    monkeypatch.setenv("EXPLORER_DATABASE_PASSWORD", "fake-password")
    arguments = ["--config", "deployment.toml", "run", "--setup", "corpus", "--eval-version", "v1"]
    assert _run_program(monkeypatch, *arguments) == EXIT_LATER


@pytest.mark.parametrize("command", [["run"], ["setups", "regression"], ["compare"]])
def test_help_of_a_command_works_without_a_deployment(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], command: list[str]
) -> None:
    assert _run_program(monkeypatch, *command, "--help") == 0
    assert "Usage" in capsys.readouterr().out
