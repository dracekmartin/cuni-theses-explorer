"""Verdicts of the regression of setups, one JSON file next to each setup file.

A regression runs a setup on a version of the evaluation set and compares its run with the
run of a baseline, such as the setup of experiment 05 that the setup was rewritten from, by
the criteria of `explorer_eval.comparison`. The verdict `config/setups/<setup>.verdict.json`
records the criteria and a fingerprint of what decides the ranking: the setup file, the
files of its index specs, and the encoder of each index build with a digest of the vectors
that it gave the reference texts in the manifest of the build. A model of another revision
or another library gives other vectors and so another digest. The ids and revisions of
index builds stay out of the fingerprint, so a check without a database computes it again
from the files and the encoders that the verdict records. A setup file or an index spec
changed after the regression then no longer matches the verdict, and a setup without
a verdict fails the check too.
"""

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from explorer.domain import ConfigurationError
from explorer.models.reference import ReferenceOutputs
from explorer.search.setups import LoadedSetup
from explorer_eval.comparison import CRITERIA, Comparison

# Relative to the root of the repository.
SETUPS = Path("config/setups")
INDEX_SPECS = Path("config/index-specs")


class BuildEncoder(BaseModel):
    """The encoder that embedded the chunks of one index build, as its manifest shows it."""

    model_config = ConfigDict(frozen=True)

    # The name and the parameters of the encoder, such as
    # `{"name":"embed.bge-m3.v1","params":{}}`.
    encoder: str
    # 16 hexadecimal digits of SHA-256 over the reference outputs in the manifest.
    reference_outputs: str


class CriterionRecord(BaseModel):
    """A criterion of `explorer_eval.comparison.Criterion` as the verdict file holds it."""

    model_config = ConfigDict(frozen=True)

    name: str
    value: float | None
    passed: bool
    queries: int | None
    interval: tuple[float, float] | None = None


class Verdict(BaseModel):
    """The content of a verdict file."""

    model_config = ConfigDict(frozen=True)

    setup: str
    eval_version: str
    # The results files of the baseline and of the setup, relative to the root.
    baseline: str
    candidate: str
    # The encoder of each index spec that the setup searched, by the name of the spec.
    encoders: dict[str, BuildEncoder]
    fingerprint: str
    criteria: tuple[CriterionRecord, ...]
    passed: bool


def build_verdict_path(root: Path, setup: str) -> Path:
    """Return the path of the verdict of `setup`, such as `config/setups/<setup>.verdict.json`."""
    return root / SETUPS / f"{setup}.verdict.json"


def digest_reference_outputs(outputs: ReferenceOutputs) -> str:
    """Return 16 hexadecimal digits of SHA-256 over `outputs` as JSON with sorted keys.

    Equal outputs give the same digest in any process, and a change of any component of
    a vector gives another digest.
    """
    content = json.dumps(outputs.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def find_build_encoders(setup: LoadedSetup) -> dict[str, BuildEncoder]:
    """Return the encoder of each index spec that `setup` searches, by the name of the spec."""
    return {
        name: BuildEncoder(
            encoder=index.encoder.key,
            reference_outputs=digest_reference_outputs(index.reference_outputs),
        )
        for name, index in setup.searcher.indexes.items()
    }


def compute_verdict_fingerprint(
    root: Path, setup: str, encoders: Mapping[str, BuildEncoder]
) -> str:
    """Return 16 hexadecimal digits of SHA-256 over the setup, its index specs and `encoders`.

    The index specs are those that `encoders` names. A file counts with LF line breaks, so
    a working tree with CRLF gives the fingerprint of CI.

    Raises:
        ConfigurationError: The setup file or the file of an index spec cannot be read.
    """
    content = {
        "setup": _read_text(root / SETUPS / f"{setup}.toml"),
        "index_specs": {
            name: _read_text(root / INDEX_SPECS / f"{name}.toml") for name in sorted(encoders)
        },
        "encoders": {name: encoder.model_dump() for name, encoder in encoders.items()},
    }
    text = json.dumps(content, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def write_verdict(
    root: Path,
    setup: str,
    comparison: Comparison,
    files: tuple[Path, Path],
    encoders: Mapping[str, BuildEncoder],
) -> Verdict:
    """Write the verdict of `setup` from `comparison` and return it.

    `files` are the results files of the baseline and of the setup, relative to `root`.
    A failed comparison is written too, so the check of the verdicts fails until the
    regression passes.

    Raises:
        ConfigurationError: The setup file or the file of an index spec cannot be read.
    """
    baseline, candidate = files
    verdict = Verdict(
        setup=setup,
        eval_version=comparison.version,
        baseline=baseline.as_posix(),
        candidate=candidate.as_posix(),
        encoders=dict(encoders),
        fingerprint=compute_verdict_fingerprint(root, setup, encoders),
        criteria=tuple(
            CriterionRecord(
                name=criterion.name,
                value=criterion.value,
                passed=criterion.passed,
                queries=criterion.queries,
                interval=criterion.interval,
            )
            for criterion in comparison.criteria
        ),
        passed=comparison.passed,
    )
    path = build_verdict_path(root, setup)
    temporary = path.with_name(path.name + ".tmp")
    # LF on every system, so the committed file has the same bytes everywhere.
    with temporary.open("w", encoding="utf-8", newline="\n") as file:
        file.write(verdict.model_dump_json(indent=2) + "\n")
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)
    return verdict


def list_setup_files(root: Path) -> tuple[Path, ...]:
    """Return the setup files in `config/setups/`, sorted by name."""
    return tuple(sorted((root / SETUPS).glob("*.toml")))


def list_verdict_files(root: Path) -> tuple[Path, ...]:
    """Return the verdict files in `config/setups/`, sorted by name."""
    return tuple(sorted((root / SETUPS).glob("*.verdict.json")))


def check_verdicts(root: Path) -> tuple[str, ...]:
    """Return one problem for each setup without a verdict and each verdict that does not pass.

    The setups without a verdict come first. A verdict does not pass when it cannot be read,
    failed, holds other criteria than `CRITERIA`, or no longer matches. It no longer matches
    when its setup file or the file of an index spec changed, or when it names another setup
    than its file, as a copy of the verdict of another setup would. The encoders count as
    the verdict recorded them, because only the manifests of the builds in the database know
    them. Each problem names the file and the command that runs the regression again.
    """
    judged = {path.name.removesuffix(".verdict.json") for path in list_verdict_files(root)}
    problems = [
        f"{(SETUPS / path.name).as_posix()}: no verdict, run explorer-eval setups regression"
        f" --setup {path.stem} --eval-version <version> --baseline <results file>"
        for path in list_setup_files(root)
        if path.stem not in judged
    ]
    for path in list_verdict_files(root):
        name = (SETUPS / path.name).as_posix()
        setup = path.name.removesuffix(".verdict.json")
        try:
            verdict = Verdict.model_validate_json(path.read_bytes())
        except OSError as err:
            problems.append(f"{name}: cannot read ({err.strerror})")
            continue
        except ValidationError:
            # The message of pydantic quotes the content of the file.
            problems.append(
                f"{name}: not a verdict file, run explorer-eval setups regression --setup {setup}"
            )
            continue
        command = (
            f"explorer-eval setups regression --setup {setup}"
            f" --eval-version {verdict.eval_version} --baseline {verdict.baseline}"
        )
        if verdict.setup != setup:
            problems.append(f"{name}: the verdict of {verdict.setup}, run {command}")
            continue
        if tuple(criterion.name for criterion in verdict.criteria) != CRITERIA:
            problems.append(f"{name}: criteria that the regression no longer uses, run {command}")
            continue
        try:
            fingerprint = compute_verdict_fingerprint(root, setup, verdict.encoders)
        except ConfigurationError as err:
            problems.append(f"{name}: {err}, run {command}")
            continue
        if fingerprint != verdict.fingerprint:
            problems.append(f"{name}: the setup or an index spec changed, run {command}")
        elif not verdict.passed:
            problems.append(f"{name}: the regression failed, see its criteria, run {command}")
    return tuple(problems)


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").replace("\r\n", "\n")
    except OSError as err:
        raise ConfigurationError(f"{path}: cannot read ({err.strerror})") from err
    except UnicodeDecodeError as err:
        raise ConfigurationError(f"{path}: cannot read, not in UTF-8") from err
