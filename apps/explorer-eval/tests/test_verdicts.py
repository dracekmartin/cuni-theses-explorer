import json
import shutil
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path

import pytest
import typer
from hypothesis import given
from hypothesis import strategies as st
from typer.testing import CliRunner

from explorer.models.reference import ReferenceOutput, ReferenceOutputs
from explorer.search.platform import PlatformWrapper
from explorer_eval.cli import create_app
from explorer_eval.comparison import CRITERIA, score_results
from explorer_eval.verdicts import (
    BuildEncoder,
    Verdict,
    build_verdict_path,
    check_verdicts,
    compute_verdict_fingerprint,
    digest_reference_outputs,
    find_build_encoders,
)

_REPOSITORY = Path(__file__).parents[3]
_SETUP = "bge-m3-dense"
_SPEC = "chunks-1000.bge-m3"
_ENCODERS = {_SPEC: BuildEncoder(encoder="fake-encoder", reference_outputs="0123456789abcdef")}
_REGRESSION = [
    "setups",
    "regression",
    "--setup",
    _SETUP,
    "--eval-version",
    "v1",
    "--baseline",
    "results/baseline.json",
]


def _opener(
    platform: PlatformWrapper,
) -> Callable[[str, Path | None], AbstractContextManager[PlatformWrapper]]:
    @contextmanager
    def open_setup(name: str, config: Path | None) -> Generator[PlatformWrapper]:
        assert (name, config) == (_SETUP, None)
        yield platform

    return open_setup


def _repository(new_root: Callable[[str], Path]) -> Path:
    root = new_root("repository")
    for folder, name in (("setups", _SETUP), ("index-specs", _SPEC)):
        (root / "config" / folder).mkdir(parents=True)
        shutil.copy(_REPOSITORY / "config" / folder / f"{name}.toml", root / "config" / folder)
    return root


def _write_baseline(root: Path, platform: PlatformWrapper, *, reverse: bool = False) -> None:
    """Make the baseline a scored run of the setup itself, with its rankings reversed or not."""
    result = CliRunner().invoke(
        create_app(_opener(platform), root), ["run", "--setup", _SETUP, "--eval-version", "v1"]
    )
    assert result.exit_code == 0, result.output
    lines = (root / f"data/runs/explorer-eval/v1/{_SETUP}.run").read_text(encoding="utf-8")
    rows = [line.split() for line in lines.splitlines()]
    if reverse:
        by_query: dict[str, list[list[str]]] = {}
        for row in rows:
            by_query.setdefault(row[0], []).append(row)
        rows = [
            [query, "Q0", row[2], str(rank), row[4], "baseline"]
            for query, ranked in by_query.items()
            for rank, row in enumerate(reversed(ranked), start=1)
        ]
    (root / "data/runs/baseline.run").write_text(
        "".join(" ".join(row) + "\n" for row in rows), encoding="utf-8"
    )
    content = {"setup": "baseline", "run": "data/runs/baseline.run"}
    (root / "results/baseline.json").write_text(json.dumps(content), encoding="utf-8")
    score_results(root, "v1", Path("results/baseline.json"))


def test_regression_writes_a_passed_verdict_that_the_check_accepts(
    platform: PlatformWrapper, new_root: Callable[[str], Path]
) -> None:
    root = _repository(new_root)
    _write_baseline(root, platform)
    app = create_app(_opener(platform), root)
    result = CliRunner().invoke(app, _REGRESSION)
    assert result.exit_code == 0, result.output
    verdict = Verdict.model_validate_json(build_verdict_path(root, _SETUP).read_bytes())
    assert verdict.passed
    assert verdict.encoders == find_build_encoders(platform.setup)
    assert verdict.baseline == "results/baseline.json"
    assert verdict.candidate == f"results/v1/{_SETUP}.json"
    assert tuple(criterion.name for criterion in verdict.criteria) == CRITERIA
    assert [criterion.interval for criterion in verdict.criteria[2:4]] == [(0.0, 0.0)] * 2
    result = CliRunner().invoke(app, ["setups", "check"])
    assert result.exit_code == 0, result.output


def test_changed_setup_fails_the_check_with_the_command_of_the_regression(
    platform: PlatformWrapper, new_root: Callable[[str], Path]
) -> None:
    root = _repository(new_root)
    _write_baseline(root, platform)
    app = create_app(_opener(platform), root)
    assert CliRunner().invoke(app, _REGRESSION).exit_code == 0
    with (root / "config" / "setups" / f"{_SETUP}.toml").open("a", encoding="utf-8") as file:
        file.write("# A change of the setup.\n")
    result = CliRunner().invoke(app, ["setups", "check"])
    assert result.exit_code == 1
    assert " ".join(_REGRESSION) in result.output


def test_failed_regression_writes_its_verdict_and_fails_the_check(
    platform: PlatformWrapper, new_root: Callable[[str], Path]
) -> None:
    root = _repository(new_root)
    _write_baseline(root, platform, reverse=True)
    app = create_app(_opener(platform), root)
    result = CliRunner().invoke(app, _REGRESSION)
    assert result.exit_code == 1, result.output
    verdict = Verdict.model_validate_json(build_verdict_path(root, _SETUP).read_bytes())
    assert not verdict.passed
    assert check_verdicts(root) == (
        f"config/setups/{_SETUP}.verdict.json: the regression failed, see its criteria,"
        f" run {' '.join(['explorer-eval', *_REGRESSION])}",
    )


def test_fingerprint_counts_files_with_crlf_as_with_lf(new_root: Callable[[str], Path]) -> None:
    root = _repository(new_root)
    before = compute_verdict_fingerprint(root, _SETUP, _ENCODERS)
    setup = root / "config" / "setups" / f"{_SETUP}.toml"
    setup.write_bytes(setup.read_bytes().replace(b"\n", b"\r\n"))
    assert compute_verdict_fingerprint(root, _SETUP, _ENCODERS) == before


def test_fingerprint_changes_with_the_reference_outputs_of_a_build(
    new_root: Callable[[str], Path],
) -> None:
    root = _repository(new_root)
    other = {_SPEC: BuildEncoder(encoder="fake-encoder", reference_outputs="fedcba9876543210")}
    assert compute_verdict_fingerprint(root, _SETUP, other) != compute_verdict_fingerprint(
        root, _SETUP, _ENCODERS
    )


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ("verdict", "not a verdict file"),
        ("index spec", "cannot read"),
        ("index spec in cp1250", "not in UTF-8"),
    ],
)
def test_verdict_that_cannot_be_checked_is_a_problem(
    platform: PlatformWrapper, new_root: Callable[[str], Path], change: str, problem: str
) -> None:
    root = _repository(new_root)
    _write_baseline(root, platform)
    assert CliRunner().invoke(create_app(_opener(platform), root), _REGRESSION).exit_code == 0
    if change == "verdict":
        build_verdict_path(root, _SETUP).write_text("{}", encoding="utf-8")
    elif change == "index spec":
        (root / "config" / "index-specs" / f"{_SPEC}.toml").unlink()
    else:
        spec = root / "config" / "index-specs" / f"{_SPEC}.toml"
        spec.write_bytes("# Pasáže\n".encode("cp1250") + spec.read_bytes())
    (found,) = check_verdicts(root)
    assert problem in found


def test_verdict_copied_for_another_setup_fails_the_check(
    platform: PlatformWrapper, new_root: Callable[[str], Path]
) -> None:
    root = _repository(new_root)
    _write_baseline(root, platform)
    assert CliRunner().invoke(create_app(_opener(platform), root), _REGRESSION).exit_code == 0
    setups = root / "config" / "setups"
    shutil.copy(setups / f"{_SETUP}.toml", setups / "other-setup.toml")
    shutil.copy(build_verdict_path(root, _SETUP), build_verdict_path(root, "other-setup"))
    (problem,) = check_verdicts(root)
    assert problem.startswith(f"config/setups/other-setup.verdict.json: the verdict of {_SETUP}")


def test_changed_index_spec_fails_the_check(
    platform: PlatformWrapper, new_root: Callable[[str], Path]
) -> None:
    root = _repository(new_root)
    _write_baseline(root, platform)
    assert CliRunner().invoke(create_app(_opener(platform), root), _REGRESSION).exit_code == 0
    with (root / "config" / "index-specs" / f"{_SPEC}.toml").open("a", encoding="utf-8") as file:
        file.write("# A change of the index spec.\n")
    (problem,) = check_verdicts(root)
    assert "the setup or an index spec changed" in problem


def test_verdict_names_an_absolute_baseline_from_the_root(
    platform: PlatformWrapper, new_root: Callable[[str], Path]
) -> None:
    root = _repository(new_root)
    _write_baseline(root, platform)
    arguments = [*_REGRESSION[:-1], str(root / "results" / "baseline.json")]
    assert CliRunner().invoke(create_app(_opener(platform), root), arguments).exit_code == 0
    verdict = Verdict.model_validate_json(build_verdict_path(root, _SETUP).read_bytes())
    assert verdict.baseline == "results/baseline.json"


def test_baseline_outside_the_root_is_refused(
    platform: PlatformWrapper, new_root: Callable[[str], Path], tmp_path: Path
) -> None:
    root = _repository(new_root)
    arguments = [*_REGRESSION[:-1], str(tmp_path / "elsewhere.json")]
    app = create_app(_opener(platform), root)
    result = CliRunner().invoke(app, arguments, standalone_mode=False)
    assert isinstance(result.exception, typer.BadParameter)


def test_verdict_that_cannot_be_read_is_a_problem(new_root: Callable[[str], Path]) -> None:
    root = _repository(new_root)
    # A folder under the name of a verdict file, which no read of a file opens.
    build_verdict_path(root, "broken").mkdir()
    (_, problem) = check_verdicts(root)
    assert problem.startswith("config/setups/broken.verdict.json: cannot read")


def test_setup_without_a_verdict_fails_the_check_with_the_command_of_the_regression(
    platform: PlatformWrapper, new_root: Callable[[str], Path]
) -> None:
    root = _repository(new_root)
    result = CliRunner().invoke(create_app(_opener(platform), root), ["setups", "check"])
    assert result.exit_code == 1
    assert f"config/setups/{_SETUP}.toml: no verdict" in result.output
    assert f"explorer-eval setups regression --setup {_SETUP} " in result.output


def test_verdict_of_other_criteria_fails_the_check(
    platform: PlatformWrapper, new_root: Callable[[str], Path]
) -> None:
    root = _repository(new_root)
    _write_baseline(root, platform)
    assert CliRunner().invoke(create_app(_opener(platform), root), _REGRESSION).exit_code == 0
    path = build_verdict_path(root, _SETUP)
    content = json.loads(path.read_text(encoding="utf-8"))
    content["criteria"][2]["name"] = "mrr@10 p-value"
    path.write_text(json.dumps(content), encoding="utf-8")
    (problem,) = check_verdicts(root)
    assert "criteria that the regression no longer uses" in problem


_VECTORS = st.lists(
    st.floats(min_value=-1, max_value=1, allow_nan=False, width=32), min_size=1, max_size=4
)


def _outputs(vectors: list[list[float]]) -> ReferenceOutputs:
    return ReferenceOutputs(
        outputs=tuple(
            ReferenceOutput(kind="query", text=f"fake text {number}", vector=tuple(vector))
            for number, vector in enumerate(vectors)
        )
    )


@given(st.lists(_VECTORS, min_size=1, max_size=3), st.data())
def test_digest_of_reference_outputs_changes_with_any_component(
    vectors: list[list[float]], data: st.DataObject
) -> None:
    digest = digest_reference_outputs(_outputs(vectors))
    assert len(digest) == 16
    assert digest == digest_reference_outputs(_outputs([list(vector) for vector in vectors]))
    row = data.draw(st.integers(min_value=0, max_value=len(vectors) - 1))
    column = data.draw(st.integers(min_value=0, max_value=len(vectors[row]) - 1))
    changed = [list(vector) for vector in vectors]
    changed[row][column] += 0.5
    assert digest_reference_outputs(_outputs(changed)) != digest


def test_build_encoder_names_the_encoder_and_the_digest_of_the_index(
    platform: PlatformWrapper,
) -> None:
    (index,) = platform.setup.searcher.indexes.values()
    assert find_build_encoders(platform.setup) == {
        _SPEC: BuildEncoder(
            encoder=index.encoder.key,
            reference_outputs=digest_reference_outputs(index.reference_outputs),
        )
    }
