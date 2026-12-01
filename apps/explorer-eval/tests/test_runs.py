import importlib.util
import itertools
import json
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType

import pytest

from explorer.domain import ConfigurationError
from explorer.search.platform import PlatformWrapper
from explorer.testing.fake_index import FakeChunk
from explorer_eval.runs import RunFiles, evaluate_setup, read_queries

_REPOSITORY = Path(__file__).parents[3]
_SETUP = "bge-m3-dense"


def _never() -> bool:
    return False


def _stop_after(searches: int) -> Callable[[], bool]:
    # evaluate_setup calls stop once before each search.
    calls = itertools.count()
    return lambda: next(calls) >= searches


def _evaluate(platform: PlatformWrapper, root: Path, stop: Callable[[], bool] = _never) -> bool:
    files = RunFiles.for_setup(root, "v1", _SETUP)
    return evaluate_setup(platform, read_queries(files.queries), files, stop)


def _load_score_script(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    folder = _REPOSITORY / "eval"
    # score.py imports metrics.py from its own folder, which is not a package.
    monkeypatch.setattr(sys, "path", [str(folder), *sys.path])
    spec = importlib.util.spec_from_file_location("explorer_eval_tests_score", folder / "score.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_score_py_scores_the_run_that_the_results_file_names(
    platform: PlatformWrapper,
    new_root: Callable[[str], Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = new_root("repository")
    assert _evaluate(platform, root)
    score = _load_score_script(monkeypatch)
    monkeypatch.setattr(score, "REPO_ROOT", root)
    results = f"results/v1/{_SETUP}.json"
    monkeypatch.setattr(sys, "argv", ["score.py", "--version", "v1", "--results", results])
    score.main()
    metrics = json.loads((root / results).read_text(encoding="utf-8"))["metrics"]
    assert metrics["known_item"]["all"]["queries"] == 3
    # The fake encoder knows no translation, so only the Czech queries find their target first.
    assert metrics["known_item"]["by_lang"]["cs->cs"]["mrr@10"] == 1.0
    assert metrics["topic"]["all"]["queries"] == 1


def test_run_has_trec_lines_ranked_from_1_with_lf_line_breaks(
    platform: PlatformWrapper, new_root: Callable[[str], Path]
) -> None:
    root = new_root("repository")
    assert _evaluate(platform, root)
    content = (root / f"data/runs/explorer-eval/v1/{_SETUP}.run").read_bytes()
    assert b"\r" not in content
    lines = content.splitlines()
    first = lines[0].decode().split()
    assert first[:4] == ["ki-0001-about-short-cs", "Q0", "fake-0001", "1"]
    assert first[5] == _SETUP
    ranks = [int(line.split()[3]) for line in lines if line.startswith(b"topic-01-cs ")]
    assert ranks == list(range(1, len(ranks) + 1))


def test_run_keeps_at_most_100_theses_per_query(
    platform_over: Callable[[Sequence[FakeChunk]], PlatformWrapper],
    new_root: Callable[[str], Path],
) -> None:
    chunks = [FakeChunk(n, f"fake-{n:04d}", "Dějiny pivovarnictví.") for n in range(1, 121)]
    root = new_root("repository")
    assert _evaluate(platform_over(chunks), root)
    lines = (root / f"data/runs/explorer-eval/v1/{_SETUP}.run").read_text(encoding="utf-8")
    per_query = Counter(line.split()[0] for line in lines.splitlines())
    assert set(per_query.values()) == {100}


def test_results_file_names_the_run_setup_and_index_builds(
    platform: PlatformWrapper, new_root: Callable[[str], Path]
) -> None:
    root = new_root("repository")
    assert _evaluate(platform, root)
    results = json.loads((root / f"results/v1/{_SETUP}.json").read_text(encoding="utf-8"))
    assert results["experiment"] == "explorer-eval"
    assert results["run"] == f"data/runs/explorer-eval/v1/{_SETUP}.run"
    assert results["fingerprint"] == platform.setup.fingerprint
    assert results["pipeline"]["output"] == "theses"
    assert results["pipeline"]["indexes"] == {
        "chunks-1000.bge-m3": {"build": "fake-build-1", "snapshot": "fake-snapshot-1"}
    }
    assert results["cost"]["query_ms_median"] is not None
    assert list(results["cost"]["stage_ms_median"]) == [
        "analysis",
        "chunks",
        "theses",
        "visibility",
    ]
    assert results["refused_queries"] == []


@pytest.mark.parametrize("searches", [0, 1, 3])
def test_stopped_run_continues_to_the_files_of_an_uninterrupted_run(
    platform: PlatformWrapper, new_root: Callable[[str], Path], searches: int
) -> None:
    whole, stopped = new_root("whole"), new_root("stopped")
    assert _evaluate(platform, whole)
    assert not _evaluate(platform, stopped, _stop_after(searches))
    progress = stopped / f"data/runs/explorer-eval/v1/{_SETUP}.progress.jsonl"
    assert len(progress.read_text(encoding="utf-8").splitlines()) == 1 + searches
    assert not (stopped / f"data/runs/explorer-eval/v1/{_SETUP}.run").exists()

    assert _evaluate(platform, stopped)
    _assert_same_files(whole, stopped)


@pytest.mark.parametrize(
    "content",
    [
        # Written for another setup, with an answer that must not reach the run.
        b'{"fingerprint": "0000000000000000", "queries": "0000000000000000"}\n'
        b'{"query": "ki-0001-about-short-cs", "refused": false, "seconds": 0.1, "stages": {},'
        b' "theses": [["fake-0003", 0.9]]}\n',
        b'{"fingerprint": ',
        b"\xff\xfe\n",
        b"",
    ],
    ids=["another setup", "header cut short", "not utf-8", "empty"],
)
def test_run_starts_again_over_a_progress_file_that_it_cannot_continue(
    platform: PlatformWrapper, new_root: Callable[[str], Path], content: bytes
) -> None:
    whole, rerun = new_root("whole"), new_root("rerun")
    assert _evaluate(platform, whole)
    progress = rerun / f"data/runs/explorer-eval/v1/{_SETUP}.progress.jsonl"
    progress.parent.mkdir(parents=True)
    progress.write_bytes(content)
    assert _evaluate(platform, rerun)
    _assert_same_files(whole, rerun)


def _add_line_cut_short(content: bytes) -> bytes:
    return content + b'{"query": "ki-'


def _remove_last_line_break(content: bytes) -> bytes:
    return content.rstrip(b"\r\n")


@pytest.mark.parametrize(
    ("cut", "searches"),
    [(_add_line_cut_short, 2), (_remove_last_line_break, 3)],
    ids=["line cut short", "whole line without its line break"],
)
def test_answer_without_its_line_break_is_searched_again(
    platform: PlatformWrapper,
    new_root: Callable[[str], Path],
    cut: Callable[[bytes], bytes],
    searches: int,
) -> None:
    whole, stopped = new_root("whole"), new_root("stopped")
    assert _evaluate(platform, whole)
    assert not _evaluate(platform, stopped, _stop_after(2))
    progress = stopped / f"data/runs/explorer-eval/v1/{_SETUP}.progress.jsonl"
    progress.write_bytes(cut(progress.read_bytes()))
    calls = Counter[str]()

    def count() -> bool:
        calls["stop"] += 1
        return False

    assert _evaluate(platform, stopped, count)
    assert calls["stop"] == searches
    _assert_same_files(whole, stopped)


def test_refused_query_has_no_theses_and_is_listed_in_the_results(
    platform: PlatformWrapper, new_root: Callable[[str], Path]
) -> None:
    root = new_root("repository")
    queries = root / "eval" / "v1" / "queries.jsonl"
    blank = {"id": "ki-0003-title-cs", "type": "title", "text": "   "}
    with queries.open("a", encoding="utf-8") as file:
        file.write(json.dumps(blank) + "\n")
    assert _evaluate(platform, root)
    run = (root / f"data/runs/explorer-eval/v1/{_SETUP}.run").read_text(encoding="utf-8")
    assert "ki-0003-title-cs" not in run
    results = json.loads((root / f"results/v1/{_SETUP}.json").read_text(encoding="utf-8"))
    assert results["refused_queries"] == ["ki-0003-title-cs"]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ('{"id": "q-1"}\n', "queries.jsonl:1: not an object"),
        ('["q-1", "text"]\n', "queries.jsonl:1: not an object"),
        ('{"id": "q-1", "text": "a"\n', "queries.jsonl:1: not an object"),
        ('{"id": "q-1", "text": "a"}\n\n{"id": "q-1", "text": "b"}\n', ":3: the id 'q-1' comes"),
        ("\n", "no query"),
    ],
)
def test_queries_that_are_not_an_evaluation_set_are_a_configuration_error(
    tmp_path: Path, content: str, message: str
) -> None:
    path = tmp_path / "queries.jsonl"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ConfigurationError, match=message):
        read_queries(path)


def test_missing_queries_are_a_configuration_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="cannot read the queries"):
        read_queries(tmp_path / "queries.jsonl")


def test_queries_in_another_encoding_are_a_configuration_error(tmp_path: Path) -> None:
    path = tmp_path / "queries.jsonl"
    path.write_bytes('{"id": "q-1", "text": "dějiny"}\n'.encode("cp1250"))
    with pytest.raises(ConfigurationError, match="not in UTF-8"):
        read_queries(path)


def test_version_outside_the_evaluation_set_is_a_configuration_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="not a version"):
        RunFiles.for_setup(tmp_path, "../v1", _SETUP)


def test_part_of_a_version_gets_folders_of_its_own(tmp_path: Path) -> None:
    files = RunFiles.for_setup(tmp_path, "v2/dev", _SETUP)
    assert files.queries == tmp_path / "eval" / "v2" / "dev" / "queries.jsonl"
    assert files.run_name == f"data/runs/explorer-eval/v2/dev/{_SETUP}.run"
    assert files.results == tmp_path / "results" / "v2" / "dev" / f"{_SETUP}.json"


def _assert_same_files(expected: Path, actual: Path) -> None:
    run = f"data/runs/explorer-eval/v1/{_SETUP}.run"
    assert (actual / run).read_bytes() == (expected / run).read_bytes()
    results = f"results/v1/{_SETUP}.json"
    wanted = json.loads((expected / results).read_text(encoding="utf-8"))
    found = json.loads((actual / results).read_text(encoding="utf-8"))
    # The times of the queries differ from run to run.
    assert {**found, "cost": None} == {**wanted, "cost": None}
    left = sorted(path.name for path in (actual / run).parent.iterdir())
    assert left == [f"{_SETUP}.run"]
