import json
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from pathlib import Path

import pytest
import typer
from hypothesis import given
from hypothesis import strategies as st
from typer.testing import CliRunner

from explorer.domain import ConfigurationError, Unavailable
from explorer.search.platform import PlatformWrapper
from explorer_eval import comparison
from explorer_eval.cli import create_app
from explorer_eval.comparison import CRITERIA, bootstrap_interval, compare_results

# The queries of the evaluation set in the fixture new_root.
_RANKINGS = {
    "ki-0001-about-short-cs": ["fake-0001", "fake-0002", "fake-0003"],
    "ki-0001-about-short-en": ["fake-0004", "fake-0001", "fake-0002"],
    "ki-0002-title-cs": ["fake-0002", "fake-0004", "fake-0001"],
    "topic-01-cs": ["fake-0006", "fake-0005", "fake-0003"],
}


def _reversed() -> dict[str, list[str]]:
    return {query_id: ranking[::-1] for query_id, ranking in _RANKINGS.items()}


def _write_results(
    root: Path,
    name: str,
    rankings: Mapping[str, Sequence[str]] = _RANKINGS,
    means: tuple[float, float] = (0.8944, 0.75),
    version: str | None = "v1",
) -> Path:
    run = f"data/runs/test/{name}.run"
    lines = [
        f"{query_id} Q0 {thesis} {rank} {1 / rank:.6f} {name}\n"
        for query_id, ranking in rankings.items()
        for rank, thesis in enumerate(ranking, start=1)
    ]
    (root / run).parent.mkdir(parents=True, exist_ok=True)
    (root / run).write_text("".join(lines), encoding="utf-8")
    metrics = {
        "known_item": {"all": {"queries": 3, "mrr@10": means[0]}},
        "topic": {"all": {"queries": 1, "ndcg@10": means[1]}},
    }
    results = Path(f"results/v1/{name}.json")
    content = {"setup": name, "run": run, "eval_version": version, "metrics": metrics}
    (root / results).parent.mkdir(parents=True, exist_ok=True)
    (root / results).write_text(json.dumps(content), encoding="utf-8")
    return results


def test_runs_that_rank_alike_pass_every_criterion(new_root: Callable[[str], Path]) -> None:
    root = new_root("repository")
    baseline, candidate = _write_results(root, "baseline"), _write_results(root, "candidate")
    comparison = compare_results(root, "v1", baseline, candidate)
    assert tuple(criterion.name for criterion in comparison.criteria) == CRITERIA
    assert [criterion.interval for criterion in comparison.criteria[2:4]] == [(0.0, 0.0)] * 2
    assert comparison.passed


def test_means_that_differ_by_exactly_the_limit_pass(new_root: Callable[[str], Path]) -> None:
    root = new_root("repository")
    baseline = _write_results(root, "baseline", means=(0.8944, 0.75))
    candidate = _write_results(root, "candidate", means=(0.9044, 0.74))
    comparison = compare_results(root, "v1", baseline, candidate)
    assert [criterion.value for criterion in comparison.criteria[:2]] == [0.01, 0.01]
    assert comparison.passed


def test_means_further_apart_than_the_limit_fail(new_root: Callable[[str], Path]) -> None:
    root = new_root("repository")
    baseline = _write_results(root, "baseline", means=(0.8944, 0.75))
    candidate = _write_results(root, "candidate", means=(0.9145, 0.75))
    comparison = compare_results(root, "v1", baseline, candidate)
    assert not comparison.criteria[0].passed
    assert comparison.criteria[1].passed
    assert not comparison.passed


def test_rankings_in_another_order_fail_the_overlap(new_root: Callable[[str], Path]) -> None:
    root = new_root("repository")
    baseline = _write_results(root, "baseline")
    candidate = _write_results(root, "candidate", rankings=_reversed())
    overlap = compare_results(root, "v1", baseline, candidate).criteria[-1]
    assert overlap.name == "mean rbo"
    assert overlap.value is not None
    assert overlap.value < 0.9
    assert not overlap.passed


@pytest.mark.parametrize("version", [None, "v0"])
def test_results_not_scored_for_the_version_name_score_py(
    new_root: Callable[[str], Path], version: str | None
) -> None:
    root = new_root("repository")
    baseline = _write_results(root, "baseline")
    candidate = _write_results(root, "candidate", version=version)
    with pytest.raises(ConfigurationError, match=r"eval/score\.py --version v1"):
        compare_results(root, "v1", baseline, candidate)


@pytest.mark.parametrize(
    ("content", "message"), [(None, "cannot read the results"), ("[]", "not a results file")]
)
def test_unreadable_results_are_a_configuration_error(
    new_root: Callable[[str], Path], content: str | None, message: str
) -> None:
    root = new_root("repository")
    baseline = _write_results(root, "baseline")
    candidate = Path("results/v1/candidate.json")
    if content is not None:
        (root / candidate).write_text(content, encoding="utf-8")
    with pytest.raises(ConfigurationError, match=message):
        compare_results(root, "v1", baseline, candidate)


def test_mean_that_a_results_file_lacks_fails_its_criterion(
    new_root: Callable[[str], Path],
) -> None:
    root = new_root("repository")
    baseline = _write_results(root, "baseline")
    candidate = _write_results(root, "candidate")
    content = json.loads((root / candidate).read_text(encoding="utf-8"))
    content["metrics"]["topic"] = None
    (root / candidate).write_text(json.dumps(content), encoding="utf-8")
    ndcg = compare_results(root, "v1", baseline, candidate).criteria[1]
    assert (ndcg.name, ndcg.value, ndcg.passed) == ("ndcg@10 difference", None, False)


def test_run_that_compare_runs_refuses_is_a_configuration_error(
    new_root: Callable[[str], Path],
) -> None:
    root = new_root("repository")
    baseline = _write_results(root, "baseline")
    candidate = _write_results(root, "candidate", rankings={"q-of-v0": ["fake-0001"]})
    with pytest.raises(ConfigurationError, match="the run holds no query of this version"):
        compare_results(root, "v1", baseline, candidate)


def test_output_of_compare_runs_that_is_no_comparison_is_a_configuration_error(
    new_root: Callable[[str], Path],
) -> None:
    root = new_root("repository")
    baseline, candidate = _write_results(root, "baseline"), _write_results(root, "candidate")
    (root / "eval" / "compare_runs.py").write_text("print('{}')\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="printed no comparison"):
        compare_results(root, "v1", baseline, candidate)


def _no_platform(name: str, config: Path | None) -> AbstractContextManager[PlatformWrapper]:
    raise AssertionError(f"compare opened the setup {name} of {config}")


@pytest.mark.parametrize(
    ("rankings", "code", "verdict"),
    [(_RANKINGS, 0, "the runs rank alike"), (_reversed(), 1, "a criterion failed")],
)
def test_compare_prints_the_criteria_and_exits_with_1_when_one_fails(
    new_root: Callable[[str], Path], rankings: dict[str, list[str]], code: int, verdict: str
) -> None:
    root = new_root("repository")
    baseline = _write_results(root, "baseline")
    candidate = _write_results(root, "candidate", rankings=rankings)
    app = create_app(_no_platform, root)
    arguments = ["compare", str(baseline), str(candidate), "--eval-version", "v1"]
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code == code, result.output
    assert "mrr@10 interval: " in result.output
    assert " over 3 queries " in result.output
    assert "mean rbo:" in result.output
    assert verdict in result.output


def test_compare_prints_both_bounds_of_an_interval(new_root: Callable[[str], Path]) -> None:
    root = new_root("repository")
    baseline, candidate = _write_results(root, "baseline"), _write_results(root, "candidate")
    _replace_compare_runs(root, _output(mrr=[0.004, 0.004], ndcg=[-0.002]))
    app = create_app(_no_platform, root)
    arguments = ["compare", str(baseline), str(candidate), "--eval-version", "v1"]
    result = CliRunner().invoke(app, arguments)
    assert "mrr@10 interval: 0.004 (from 0.004 to 0.004) over 2 queries pass" in result.output
    assert "ndcg@10 interval: 0.002 (from -0.002 to -0.002) over 1 queries pass" in result.output


def _replace_compare_runs(root: Path, output: object) -> None:
    script = f"import json\nprint(json.dumps({output!r}))\n"
    (root / "eval" / "compare_runs.py").write_text(script, encoding="utf-8")


def _output(mrr: list[float], ndcg: list[float]) -> dict[str, object]:
    """Return an output of eval/compare_runs.py with these differences and the overlap 1."""
    return {
        "mrr@10": {"differences": mrr},
        "ndcg@10": {"differences": ndcg},
        "rbo": {"mean": 1.0, "queries": 4},
    }


def test_interval_beyond_the_limit_fails_although_the_mean_lies_within(
    new_root: Callable[[str], Path],
) -> None:
    root = new_root("repository")
    baseline, candidate = _write_results(root, "baseline"), _write_results(root, "candidate")
    # One target of 200 lost from rank 1, so the mean is -0.005. About 8 % of the draws of
    # 200 hold the lost target three times or more, so the 5th percentile is -3 / 200.
    _replace_compare_runs(root, _output(mrr=[-1.0] + [0.0] * 199, ndcg=[0.0]))
    criteria = compare_results(root, "v1", baseline, candidate).criteria
    assert [criterion.passed for criterion in criteria] == [True, True, False, True, True]
    assert criteria[2].interval == (-0.015, 0.0)
    assert (criteria[2].value, criteria[2].queries) == (0.015, 200)


def test_interval_with_a_bound_of_exactly_the_limit_passes(
    new_root: Callable[[str], Path],
) -> None:
    root = new_root("repository")
    baseline, candidate = _write_results(root, "baseline"), _write_results(root, "candidate")
    _replace_compare_runs(root, _output(mrr=[0.01] * 3, ndcg=[-0.01]))
    criteria = compare_results(root, "v1", baseline, candidate).criteria
    assert [criterion.interval for criterion in criteria[2:4]] == [(0.01, 0.01), (-0.01, -0.01)]
    assert all(criterion.passed for criterion in criteria)


def test_interval_without_a_query_fails(new_root: Callable[[str], Path]) -> None:
    root = new_root("repository")
    baseline, candidate = _write_results(root, "baseline"), _write_results(root, "candidate")
    _replace_compare_runs(root, _output(mrr=[0.0] * 3, ndcg=[]))
    ndcg = compare_results(root, "v1", baseline, candidate).criteria[3]
    assert (ndcg.value, ndcg.passed, ndcg.queries, ndcg.interval) == (None, False, 0, None)


def test_bootstrap_of_two_differences_reaches_both_of_them() -> None:
    # A draw of two holds both values in half of the draws, so the mean is 0 in a quarter
    # of them and 1 in another quarter.
    assert bootstrap_interval([0.0, 1.0]) == (0.0, 1.0)


def test_bootstrap_without_a_difference_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one difference"):
        bootstrap_interval([])


_DIFFERENCES = st.lists(
    st.floats(min_value=-1, max_value=1, allow_nan=False), min_size=1, max_size=30
)


@given(_DIFFERENCES)
def test_bootstrap_interval_lies_between_the_smallest_and_the_largest_difference(
    differences: list[float],
) -> None:
    low, high = bootstrap_interval(differences, resamples=200)
    assert min(differences) - 1e-12 <= low <= high <= max(differences) + 1e-12


@given(_DIFFERENCES, st.floats(min_value=-1, max_value=1, allow_nan=False))
def test_bootstrap_interval_moves_with_the_differences(
    differences: list[float], shift: float
) -> None:
    low, high = bootstrap_interval(differences, resamples=200)
    moved = bootstrap_interval([value + shift for value in differences], resamples=200)
    assert moved == pytest.approx((low + shift, high + shift), abs=1e-9)


@given(_DIFFERENCES)
def test_bootstrap_interval_of_negated_differences_is_the_negated_interval(
    differences: list[float],
) -> None:
    low, high = bootstrap_interval(differences, resamples=200)
    negated = bootstrap_interval([-value for value in differences], resamples=200)
    assert negated == pytest.approx((-high, -low), abs=1e-9)
    assert bootstrap_interval(differences, resamples=200) == (low, high)


def test_comparison_that_does_not_finish_in_time_is_unavailable(
    new_root: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    root = new_root("repository")
    baseline, candidate = _write_results(root, "baseline"), _write_results(root, "candidate")
    sleeping = "import time\ntime.sleep(30)\n"
    (root / "eval" / "compare_runs.py").write_text(sleeping, encoding="utf-8")
    monkeypatch.setattr(comparison, "_TIMEOUT_SECONDS", 0.5)
    with pytest.raises(Unavailable, match="did not finish"):
        compare_results(root, "v1", baseline, candidate)


def test_error_of_compare_runs_with_a_letter_outside_ascii_is_a_configuration_error(
    new_root: Callable[[str], Path],
) -> None:
    root = new_root("Novák")
    baseline, candidate = _write_results(root, "baseline"), _write_results(root, "kandidát")
    (root / "data" / "runs" / "test" / "kandidát.run").unlink()
    with pytest.raises(ConfigurationError, match="kandidát"):
        compare_results(root, "v1", baseline, candidate)


def test_compare_outside_the_root_of_the_repository_is_refused(tmp_path: Path) -> None:
    app = create_app(_no_platform, tmp_path)
    arguments = ["compare", "baseline.json", "candidate.json", "--eval-version", "v1"]
    result = CliRunner().invoke(app, arguments, standalone_mode=False)
    assert isinstance(result.exception, typer.BadParameter)
