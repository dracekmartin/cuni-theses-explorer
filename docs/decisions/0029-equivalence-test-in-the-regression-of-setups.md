# 0029: An equivalence test in the regression of setups

Date: 2026-12-13. Status: accepted. Replaces the randomization test of decision 0021 in the
criteria of a regression, and makes a missing verdict fail the check in CI. The rest of
decision 0021 stays.

## Context

Under decision 0021 a setup passes its regression when the means of MRR@10 and of nDCG@10
differ from the baseline by at most 0.01, the paired randomization test finds no
significant difference, and the mean rank-biased overlap (RBO) is at least 0.9. The
randomization test asks whether two runs differ at all. The regression asks whether they
differ by less than 0.01, and the randomization test does not answer that:

- For the same difference, p falls as the number of queries grows. On 2026-12-01 a setup
  that searched HNSW with `depth` 400 gave MRR@10 0.886 against 0.894 of experiment 05 over
  the 1,478 known-item queries of v1. The difference of 0.008 lies within the limit, and
  the test found it significant (p = 0.0003).
- With few queries the test misses a difference that may exceed the limit. nDCG@10 counts
  only the 50 judged topics of v1. The run with `depth` 200 passed it with a difference of
  0.006 and p = 0.056, although the 90% bootstrap interval of this decision reaches 0.0117.

The randomization test passes a setup whenever the queries are too few to show
a difference. A regression should pass a setup only when the queries show that the
difference is small.

## Decision

- Two one-sided tests (TOST) replace the randomization test, for MRR@10 over the
  known-item queries and for nDCG@10 over the judged topics. A criterion passes when the
  90% confidence interval of the mean difference per query lies within ±0.01, a bound of
  exactly 0.01 included. That equals two one-sided tests at the level 0.05 each. Without
  a query the criterion fails.
- The interval comes from a paired bootstrap over queries. The queries are drawn with
  replacement 10,000 times, each draw gives the mean of its differences, and the 5th and
  the 95th percentile of these means bound the interval. The draws start from a fixed seed,
  so a verdict computed again gives the same interval.
- The means of MRR@10 and of nDCG@10 still differ by at most 0.01, and the mean RBO is
  still at least 0.9.
- `eval/compare_runs.py` prints the differences per query of both metrics, because the
  metrics are computed only in `eval/`. A value that a metric does not define counts as 0,
  as in `eval/compare.py`. `explorer-eval` computes the intervals from the differences,
  next to the other limits of the regression, and its unit tests check them.
  `eval/compare.py` keeps the randomization test for the tables of the experiments.
- The verdict records both bounds of each interval, and as the value of the criterion the
  bound farthest from zero.
- Two builds of one index spec from different machines, such as the notebook that the
  maintainer used then and a GPU of the cluster, are interchangeable when their runs pass
  the same criteria. The cosine of their chunk vectors is no criterion.
- The test in CI of decision 0021 is the command `explorer-eval setups check`, a step of
  the job `quality` after `tools/check.py`. It fails for a setup in `config/setups/` without
  a verdict, and for a verdict whose criteria differ from the current criteria by name, so
  a change of the criteria asks for every regression again.

## Consequences

- A larger evaluation set gives a narrower interval, so more queries help a setup that
  ranks like its baseline.
- The criteria are strict on v1. Of the 1,478 differences of MRR@10 in the run with
  `depth` 200, 64 are not zero and 27 of them are -1, so the interval reaches about 0.006
  on each side of the mean. A setup passes MRR@10 only when its mean lies well within
  0.01. nDCG@10 counts 50 topics, and the same run fails it although the randomization
  test passed it.
- With few queries the percentile interval of a bootstrap is a little narrower than an
  interval from the t distribution, so the test is a little more lenient than the level
  0.05. For the 50 topics of the run with `depth` 200 the bootstrap gives 0.0012 to 0.0117,
  the t distribution 0.0007 to 0.0116.
- The bootstrap over the 1,478 known-item queries takes about a second on the computer of
  the author.
- CI fails from this change until the setup `bge-m3-dense` has a passed verdict, as
  decision 0021 expects of every setup without a passed regression.
- `docs/architecture.md` and the docstrings of `explorer_eval.comparison` and
  `eval/compare_runs.py` change with the code.

## Alternatives considered

- **A randomization test for each bound.** The differences shifted by 0.01 could be tested
  with random signs, once for each bound. Random signs assume differences symmetric around
  the tested value. Of the 1,478 differences of MRR@10 in the run with `depth` 200, 1,414
  are zero, so they cannot be symmetric around 0.01 or -0.01. The test also gives two
  p-values and no interval to report.
- **The randomization test next to TOST.** It would fail a setup that TOST passes, for
  a significant difference within the limit.
