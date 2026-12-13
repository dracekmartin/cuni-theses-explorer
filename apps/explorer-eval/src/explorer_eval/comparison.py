"""The criteria by which two scored runs on one version of the evaluation set rank alike.

A setup rewritten from an experiment passes its regression only when it ranks like the
setup of the experiment, and two builds of one index spec are interchangeable only when
their runs rank alike. Both cases compare two results files that `eval/score.py` scored for
the same version. The means of MRR@10 and nDCG@10 come from the results files, which
`score_results` lets `eval/score.py` fill. The differences per query and the mean
rank-biased overlap come from `eval/compare_runs.py`. Both scripts run as programs of their
own, so every metric has one implementation, in `eval/`. The limits of the criteria live
here, with the test of equivalence: from the differences per query it shows that the means
differ by at most the limit.
"""

import os
import random
import statistics
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from explorer.domain import ConfigurationError, Unavailable

# The largest difference between the two means of MRR@10, or of nDCG@10, that passes, and
# the largest distance from zero of a bound of the interval of the mean difference.
MAX_DIFFERENCE = 0.01
# The lowest mean rank-biased overlap of the two rankings of a query that passes.
MIN_RBO = 0.9
CRITERIA = (
    "mrr@10 difference",
    "ndcg@10 difference",
    "mrr@10 interval",
    "ndcg@10 interval",
    "mean rbo",
)
"""The names of the criteria, in the order of `Comparison.criteria`.

A verdict with other names comes from other criteria, and its regression has to run again.
"""
# Enough to drop the binary fraction of a difference, far below the four decimals of a mean.
_DECIMALS = 9
# eval/compare_runs.py compares two runs of v1 in under a second on the computer of the author.
_TIMEOUT_SECONDS = 600


@dataclass(frozen=True, slots=True)
class Criterion:
    """One condition of a comparison, with the value that the two runs gave."""

    name: str
    # None when the runs give no value, such as the difference of the means of nDCG@10 on
    # a version without judged topics. For an interval the bound farthest from zero, as
    # a distance.
    value: float | None
    passed: bool
    # The queries behind an interval or behind the overlap. None for a difference of means.
    queries: int | None = None
    # The lower and the upper bound of the 90% interval of the mean difference, the run
    # minus the baseline. None for the other criteria and for an interval without a query.
    interval: tuple[float, float] | None = None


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
    `version`. The criteria come in the order of `CRITERIA`: the differences of the means of
    MRR@10 and of nDCG@10, which pass up to `MAX_DIFFERENCE`, the intervals of
    `bootstrap_interval` for MRR@10 over the known-item queries and for nDCG@10 over the
    judged topics, which pass when both bounds lie within `MAX_DIFFERENCE` of zero, and the
    mean rank-biased overlap, which passes from `MIN_RBO`. A criterion without a value, such
    as an interval without a query or the overlap of runs without a common query, fails.

    Raises:
        ConfigurationError: A results file cannot be read or holds no metrics of `version`,
            or `eval/compare_runs.py` refuses the two runs.
        Unavailable: `eval/compare_runs.py` did not finish in time.
    """
    first = _read_scored(root, baseline, version)
    second = _read_scored(root, candidate, version)
    runs = _run_compare_runs(root, version, first.run, second.run)
    mrr_difference, ndcg_difference, mrr_interval, ndcg_interval, overlap = CRITERIA
    criteria = (
        _compare_means(mrr_difference, first.metrics.mrr, second.metrics.mrr),
        _compare_means(ndcg_difference, first.metrics.ndcg, second.metrics.ndcg),
        _compare_interval(mrr_interval, runs.mrr.differences),
        _compare_interval(ndcg_interval, runs.ndcg.differences),
        Criterion(
            overlap,
            runs.rbo.mean,
            runs.rbo.mean is not None and runs.rbo.mean >= MIN_RBO,
            runs.rbo.queries,
        ),
    )
    return Comparison(version, criteria)


def bootstrap_interval(
    differences: Sequence[float], resamples: int = 10_000, seed: int = 0
) -> tuple[float, float]:
    """Return the 90% interval of the mean of `differences` from a bootstrap.

    Each of `resamples` draws takes as many differences as there are, with replacement, and
    the 5th and the 95th percentile of the means of the draws bound the interval. The draws
    start from `seed`, so the same differences give the same interval in any process. An
    interval within ±`MAX_DIFFERENCE` equals two one-sided tests of equivalence at the level
    0.05 each.

    Raises:
        ValueError: `differences` is empty.
    """
    if not differences:
        raise ValueError("a bootstrap needs at least one difference")
    # The draws must repeat from a seed and guard no secret, so a seeded generator fits.
    generator = random.Random(seed)  # noqa: S311
    means = [
        statistics.fmean(generator.choices(differences, k=len(differences)))
        for _ in range(resamples)
    ]
    # Cut points of 20 equal parts: the first is the 5th percentile, the last the 95th.
    cuts = statistics.quantiles(means, n=20, method="inclusive")
    return cuts[0], cuts[-1]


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


class _Differences(BaseModel):
    # The run minus the baseline, one value per query.
    differences: tuple[float, ...]


class _Overlap(BaseModel):
    mean: float | None
    queries: int


class _RunComparison(BaseModel):
    """The output of `eval/compare_runs.py`, without the version and the paths of the runs."""

    mrr: _Differences = Field(alias="mrr@10")
    ndcg: _Differences = Field(alias="ndcg@10")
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


def _compare_interval(name: str, differences: Sequence[float]) -> Criterion:
    if not differences:
        return Criterion(name, None, passed=False, queries=0)
    # Rounded like a difference of means, so a bound of exactly 0.01 passes.
    low, high = (round(bound, _DECIMALS) for bound in bootstrap_interval(differences))
    farthest = max(abs(low), abs(high))
    return Criterion(name, farthest, farthest <= MAX_DIFFERENCE, len(differences), (low, high))


def score_results(root: Path, version: str, results: Path) -> None:
    """Let `eval/score.py` write the metrics of `version` into the results file `results`.

    Raises:
        ConfigurationError: `eval/score.py` cannot score the file.
        Unavailable: `eval/score.py` did not finish in time.
    """
    _run_eval_script(root, "score.py", ["--version", version, "--results", results.as_posix()])


def _run_compare_runs(root: Path, version: str, baseline: str, run: str) -> _RunComparison:
    output = _run_eval_script(root, "compare_runs.py", ["--version", version, baseline, run])
    try:
        return _RunComparison.model_validate_json(output)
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
