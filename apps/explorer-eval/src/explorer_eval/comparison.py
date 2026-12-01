"""The criteria by which two scored runs on one version of the evaluation set rank alike.

A setup rewritten from an experiment passes its regression only when it ranks like the
setup of the experiment, and two builds of one index spec are interchangeable only when
their runs rank alike. Both cases compare two results files that `eval/score.py` scored for
the same version. The means of MRR@10 and nDCG@10 come from the results files, which
`score_results` lets `eval/score.py` fill. The randomization tests and the mean rank-biased
overlap come from `eval/compare_runs.py`. Both scripts run as programs of their own, so
every metric has one implementation, in `eval/`.
"""

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from explorer.domain import ConfigurationError, Unavailable

# The largest difference between the two means of MRR@10, or of nDCG@10, that passes.
MAX_DIFFERENCE = 0.01
# The lowest mean rank-biased overlap of the two rankings of a query that passes.
MIN_RBO = 0.9
# Enough to drop the binary fraction of a difference, far below the four decimals of a mean.
_DECIMALS = 9
# On the notebook the script compares two runs of v1 in about two seconds.
_TIMEOUT_SECONDS = 600


@dataclass(frozen=True, slots=True)
class Criterion:
    """One condition of a comparison, with the value that the two runs gave."""

    name: str
    # None when the runs give no value, such as the difference of the means of nDCG@10 on
    # a version without judged topics.
    value: float | None
    passed: bool
    # The queries behind a test or behind the overlap. None for a difference of means.
    queries: int | None = None


@dataclass(frozen=True, slots=True)
class Comparison:
    """The criteria of two runs on one version of the evaluation set."""

    version: str
    criteria: tuple[Criterion, ...]

    @property
    def passed(self) -> bool:
        """Return whether every criterion passed."""
        return all(criterion.passed for criterion in self.criteria)


def compare_results(root: Path, version: str, baseline: Path, candidate: Path) -> Comparison:
    """Return the criteria of the run of `candidate` against the run of `baseline`.

    Both are results files under the repository `root` that `eval/score.py` scored for
    `version`. The criteria come in this order: the differences of the means of MRR@10 and
    of nDCG@10, which pass up to `MAX_DIFFERENCE`, the randomization tests of MRR@10 and of
    nDCG@10, which pass when they test at least one query and find no significant
    difference, and the mean rank-biased overlap, which passes from `MIN_RBO`. A criterion
    without a value, such as the overlap of runs without a common query, fails.

    Raises:
        ConfigurationError: A results file cannot be read or holds no metrics of `version`,
            or `eval/compare_runs.py` refuses the two runs.
        Unavailable: `eval/compare_runs.py` did not finish in time.
    """
    first = _read_scored(root, baseline, version)
    second = _read_scored(root, candidate, version)
    tests = _run_compare_runs(root, version, first.run, second.run)
    mrr, ndcg, overlap = tests.mrr, tests.ndcg, tests.rbo
    criteria = (
        _compare_means("mrr@10 difference", first.metrics.mrr, second.metrics.mrr),
        _compare_means("ndcg@10 difference", first.metrics.ndcg, second.metrics.ndcg),
        Criterion("mrr@10 p-value", mrr.p, mrr.queries > 0 and not mrr.significant, mrr.queries),
        Criterion(
            "ndcg@10 p-value", ndcg.p, ndcg.queries > 0 and not ndcg.significant, ndcg.queries
        ),
        Criterion(
            "mean rbo",
            overlap.mean,
            overlap.mean is not None and overlap.mean >= MIN_RBO,
            overlap.queries,
        ),
    )
    return Comparison(version, criteria)


class _Means(BaseModel):
    mrr: float | None = Field(default=None, alias="mrr@10")
    ndcg: float | None = Field(default=None, alias="ndcg@10")


class _Layer(BaseModel):
    overall: _Means | None = Field(default=None, alias="all")


class _Metrics(BaseModel):
    known_item: _Layer | None = None
    topic: _Layer | None = None


class _ScoredResults(BaseModel):
    # The TREC run, relative to the root of the repository.
    run: str
    eval_version: str | None = None
    metrics: _Metrics | None = None


@dataclass(frozen=True, slots=True)
class _Scored:
    run: str
    metrics: _Means


class _Test(BaseModel):
    p: float
    significant: bool
    queries: int


class _Overlap(BaseModel):
    mean: float | None
    queries: int


class _RunTests(BaseModel):
    """The output of `eval/compare_runs.py`, without the version and the paths of the runs."""

    mrr: _Test = Field(alias="mrr@10")
    ndcg: _Test = Field(alias="ndcg@10")
    rbo: _Overlap


def _read_scored(root: Path, path: Path, version: str) -> _Scored:
    try:
        results = _ScoredResults.model_validate_json((root / path).read_bytes())
    except OSError as err:
        raise ConfigurationError(f"{path}: cannot read the results ({err.strerror})") from err
    except ValidationError:
        # The message of pydantic quotes the content of the file.
        raise ConfigurationError(
            f"{path}: not a results file as eval/README.md describes"
        ) from None
    if results.eval_version != version or results.metrics is None:
        raise ConfigurationError(
            f"{path}: no metrics of {version}, run python eval/score.py --version {version}"
            f" --results {path.as_posix()}"
        )
    known = results.metrics.known_item
    topic = results.metrics.topic
    mrr = known.overall.mrr if known and known.overall else None
    ndcg = topic.overall.ndcg if topic and topic.overall else None
    return _Scored(results.run, _Means.model_validate({"mrr@10": mrr, "ndcg@10": ndcg}))


def _compare_means(name: str, first: float | None, second: float | None) -> Criterion:
    if first is None or second is None:
        return Criterion(name, None, passed=False)
    # Otherwise 0.9044 - 0.8944 would exceed 0.01 by a binary fraction.
    difference = round(abs(second - first), _DECIMALS)
    return Criterion(name, difference, difference <= MAX_DIFFERENCE)


def score_results(root: Path, version: str, results: Path) -> None:
    """Let `eval/score.py` write the metrics of `version` into the results file `results`.

    Raises:
        ConfigurationError: `eval/score.py` cannot score the file.
        Unavailable: `eval/score.py` did not finish in time.
    """
    _run_eval_script(root, "score.py", ["--version", version, "--results", results.as_posix()])


def _run_compare_runs(root: Path, version: str, baseline: str, run: str) -> _RunTests:
    output = _run_eval_script(root, "compare_runs.py", ["--version", version, baseline, run])
    try:
        return _RunTests.model_validate_json(output)
    except ValidationError:
        raise ConfigurationError("eval/compare_runs.py printed no comparison") from None


def _run_eval_script(root: Path, name: str, arguments: list[str]) -> str:
    """Return what a script of `eval/` printed, after it ended with 0."""
    command = [sys.executable, str(root / "eval" / name), *arguments]
    # Without UTF-8 the script would write an error in the code page of Windows, and a path
    # with a letter such as á in it would not decode.
    environment = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    try:
        # A script of this repository with paths of results files and runs.
        completed = subprocess.run(  # noqa: S603
            command,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            env=environment,
            timeout=_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise Unavailable(f"eval/{name} did not finish within {_TIMEOUT_SECONDS} s") from None
    if completed.returncode != 0:
        lines = completed.stderr.strip().splitlines()
        raise ConfigurationError(f"eval/{name}: {lines[-1] if lines else 'failed'}")
    return completed.stdout
