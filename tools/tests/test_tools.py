import ast
import importlib.util
import io
from pathlib import Path
from types import ModuleType

import pytest

TOOLS = Path(__file__).resolve().parent.parent


def _load(name: str) -> ModuleType:
    # By path, so the scripts need no package and cannot clash with modules of experiments.
    spec = importlib.util.spec_from_file_location(f"tools_{name}", TOOLS / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


commit_message = _load("commit_message")
check = _load("check")
prose = _load("prose")
docs = _load("docs")
RULES = prose.load_rules()
EM_DASH = chr(0x2014)


@pytest.mark.parametrize(
    "subject",
    [
        "feat: search by language",
        "docs(eval): versions of the evaluation set",
        "feat(eval, experiments): judgments of the v2 dev part",
        "chore!: drop pre-commit",
        "fix(explorer-api)!: status of an unknown setup",
    ],
)
def test_conventional_subjects_pass(subject: str) -> None:
    assert commit_message.is_valid(subject)


@pytest.mark.parametrize(
    "subject",
    [
        "Feat: upper case type",
        "feature: unknown type",
        "feat(Api): upper case scope",
        "feat(eval,experiments): scopes without a space",
        "feat(): empty scope",
        "feat:no space",
        "feat: ",
        "Merge branch 'main'",
    ],
)
def test_other_subjects_fail(subject: str) -> None:
    assert not commit_message.is_valid(subject)


def test_subject_skips_comments_and_the_diff_of_a_verbose_commit() -> None:
    message = (
        "# Please enter the commit message\n"
        "\n"
        "fix: real subject\n"
        "# ------------------------ >8 ------------------------\n"
        "diff --git a/x b/x\n"
    )
    assert commit_message.subject(message) == "fix: real subject"


def test_a_message_file_with_a_wrong_subject_fails(tmp_path: Path) -> None:
    message = tmp_path / "COMMIT_EDITMSG"
    message.write_text("updated stuff\n", encoding="utf-8")
    assert commit_message.main([str(message)]) == 1


def _package(tmp_path: Path, modules: dict[str, str]) -> Path:
    package = tmp_path / "explorer-fake"
    for name, text in modules.items():
        path = package / "src" / "explorer_fake" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return package


def test_a_skeleton_package_may_leave_its_dependencies_unused(tmp_path: Path) -> None:
    package = _package(tmp_path, {"__init__.py": '"""Fake package."""\n', "inner/__init__.py": ""})
    assert check.deptry_args(package) == ["deptry", "src", "--ignore", "DEP002"]


def test_the_first_module_ends_the_exception_for_unused_dependencies(tmp_path: Path) -> None:
    package = _package(tmp_path, {"__init__.py": "", "core.py": "VALUE = 1\n"})
    assert check.deptry_args(package) == ["deptry", "src"]


def test_code_in_an_init_file_ends_the_exception_too(tmp_path: Path) -> None:
    package = _package(tmp_path, {"__init__.py": '"""Fake package."""\n\nVALUE = 1\n'})
    assert check.deptry_args(package) == ["deptry", "src"]


def test_ruff_gets_only_python_files_of_a_commit() -> None:
    names = ["tools/check.py", "typings/lib.pyi", "notes.ipynb", "CLAUDE.md", "compose.yaml"]
    assert check.python_files(names) == ["tools/check.py", "typings/lib.pyi", "notes.ipynb"]


def test_fix_touches_only_the_named_python_files() -> None:
    steps = check.fix_steps(["tools/check.py", "CLAUDE.md"])
    assert [step.args[-1] for step in steps] == ["tools/check.py", "tools/check.py"]
    assert check.fix_steps(["CLAUDE.md"]) == []


def test_an_em_dash_in_markdown_prose_is_reported() -> None:
    lines = prose.markdown_prose(f"Plain text {EM_DASH} more text.\n")
    assert [m.split(": ")[1] for m in prose.findings(RULES, lines, ".md")] == ["em dash"]


def test_code_in_markdown_is_not_prose() -> None:
    text = "Run `a; b` now.\n```sh\nx; y\n```\nDone.\n"
    assert prose.findings(RULES, prose.markdown_prose(text), ".md") == []


def test_a_semicolon_counts_in_markdown_but_not_in_python_comments() -> None:
    assert prose.findings(RULES, prose.markdown_prose("One; two.\n"), ".md")
    assert prose.findings(RULES, prose.python_prose("x = 1  # one; two\n"), ".py") == []


def test_listed_words_count_in_comments_and_docstrings_but_not_in_strings() -> None:
    source = '"""A robust module."""\n\nVALUE = "robust"  # leverage it\n'
    found = prose.findings(RULES, prose.python_prose(source), ".py")
    assert found == ["1: word \"robust\": 'robust'", "3: word \"leverage\": 'leverage'"]


def test_a_line_marked_as_allowed_is_skipped() -> None:
    lines = prose.markdown_prose("A robust estimator of the median. <!-- prose: allow -->\n")
    assert prose.findings(RULES, lines, ".md") == []


def test_added_lines_come_from_the_hunks_of_a_diff() -> None:
    diff = (
        "diff --git a/docs/x.md b/docs/x.md\n"
        "--- a/docs/x.md\n"
        "+++ b/docs/x.md\n"
        "@@ -3,0 +4,2 @@\n"
        "+new\n"
        "+lines\n"
        "@@ -10 +12 @@\n"
        "-old\n"
        "+changed\n"
        "diff --git a/gone.md b/gone.md\n"
        "--- a/gone.md\n"
        "+++ /dev/null\n"
        "@@ -1 +0,0 @@\n"
        "-x\n"
    )
    assert prose.added_lines(diff) == {"docs/x.md": {4, 5, 12}}


def test_commit_subjects_are_checked_as_plain_text() -> None:
    found = prose.check_subjects([f"feat: search {EM_DASH} faster", "fix: plain subject"])
    assert len(found) == 1
    assert "em dash" in found[0]


def test_the_copy_holds_only_the_typography_and_the_english_words() -> None:
    text = "# comment\n[typografie]\n!;\n[en]\n# more\nrobust\n[cs]\nrobustn*\n"
    assert prose.rule_lines(text, ("typografie", "en")) == ["[typografie]", "!;", "[en]", "robust"]


def test_an_action_without_a_full_commit_sha_is_reported(tmp_path: Path) -> None:
    sha = "0" * 40
    (tmp_path / "workflows").mkdir()
    (tmp_path / "workflows" / "ci.yml").write_text(
        "steps:\n"
        "  - uses: actions/checkout@v4\n"
        f"  - uses: actions/cache/restore@{sha} # v4.3.0\n"
        "  - uses: ./local-action\n"
        "    uses: docker://alpine:3\n",
        encoding="utf-8",
    )
    assert check.unpinned_actions(tmp_path) == [
        "workflows/ci.yml:2: actions/checkout@v4 needs a full commit SHA"
    ]


def test_audit_lets_a_listed_vulnerability_pass_only_until_a_fix_exists(tmp_path: Path) -> None:
    ignore = tmp_path / "audit-ignore.txt"
    ignore.write_text("# header\nGHSA-aaaa-bbbb-cccc no fix yet, parser not used\n", "utf-8")
    args = check.audit_args(ignore)
    assert args[-2:] == ["--ignore-until-fixed", "GHSA-aaaa-bbbb-cccc"]
    assert args[5:7] == ["--no-group", "experiments"]


def test_the_web_ui_needs_an_entry_in_dependabot(tmp_path: Path) -> None:
    (tmp_path / ".github").mkdir()
    config = tmp_path / ".github" / "dependabot.yml"
    config.write_text("updates:\n  - package-ecosystem: github-actions\n", encoding="utf-8")
    assert check.dependabot_covers_web(tmp_path) == []
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "package.json").write_text("{}", encoding="utf-8")
    assert len(check.dependabot_covers_web(tmp_path)) == 1
    config.write_text("updates:\n  - package-ecosystem: npm\n", encoding="utf-8")
    assert check.dependabot_covers_web(tmp_path) == []


def test_a_longer_fence_holds_a_shorter_one_and_indentation_is_allowed() -> None:
    text = "````md\n```sh\nx; y\n```\n````\nAfter.\n  ~~~\n  a; b\n  ~~~\n"
    assert prose.findings(RULES, prose.markdown_prose(text), ".md") == []


def test_an_html_entity_is_no_semicolon_but_mdash_is_an_em_dash() -> None:
    assert prose.findings(RULES, prose.markdown_prose("A&nbsp;B and C\n"), ".md") == []
    found = prose.findings(RULES, prose.markdown_prose("Text &mdash; more.\n"), ".md")
    assert [m.split(": ")[1] for m in found] == ["em dash"]


def test_the_allow_marker_works_inside_inline_code() -> None:
    lines = prose.markdown_prose("A robust estimator. `prose: allow`\n")
    assert prose.findings(RULES, lines, ".md") == []


def test_inline_code_in_a_docstring_is_not_prose() -> None:
    source = '"""Return the `robust_scale` of a sample."""\n'
    assert prose.findings(RULES, prose.python_prose(source), ".py") == []


def test_a_separator_at_the_end_of_a_line_is_reported() -> None:
    lines = prose.markdown_prose("Split the text " + chr(0x2013) + "\nnext line.\n")
    found = prose.findings(RULES, lines, ".md")
    assert [m.split(": ")[0] for m in found] == ["1"]


def test_a_path_with_a_space_and_a_quoted_path_are_read_from_the_header() -> None:
    diff = (
        "diff --git a/my notes.md b/my notes.md\n"
        "--- a/my notes.md\t\n"
        "+++ b/my notes.md\t\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
        'diff --git "a/say \\"hi\\".md" "b/say \\"hi\\".md"\n'
        '+++ "b/say \\"hi\\".md"\n'
        "@@ -0,0 +1 @@\n"
        "+++ an added line that starts with two plus signs\n"
    )
    assert prose.added_lines(diff) == {"my notes.md": {1}, 'say "hi".md': {1}}


def test_a_missing_list_of_exceptions_means_no_exceptions(tmp_path: Path) -> None:
    assert check.audit_args(tmp_path / "missing.txt")[-2:] == ["--no-group", "experiments"]


def test_a_commented_npm_entry_does_not_count(tmp_path: Path) -> None:
    (tmp_path / ".github").mkdir()
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "package.json").write_text("{}", encoding="utf-8")
    (tmp_path / ".github" / "dependabot.yml").write_text(
        "updates:\n  # - package-ecosystem: npm\n", encoding="utf-8"
    )
    assert len(check.dependabot_covers_web(tmp_path)) == 1


def test_a_message_has_only_its_subject() -> None:
    assert commit_message.problems("feat: x\n\n# a comment of git\n", set()) == []
    found = commit_message.problems("feat: x\n\nWhy it was needed.\n", set())
    assert found == ["The message has more than its subject: feat: x"]


def test_a_scope_names_a_folder_of_the_repository_or_deps() -> None:
    known = {"eval", "experiments"}
    assert commit_message.problems("feat(eval, experiments): x\n", known) == []
    assert commit_message.problems("chore(deps): bump ruff\n", known) == []
    assert commit_message.problems("feat(expriments): x\n", known) == [
        "No folder of the repository is called expriments: feat(expriments): x"
    ]


def test_messages_on_standard_input_are_separated_by_nul(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("fix: one\n\0fix: two\n\nA body.\n\0"))
    assert commit_message.main(["-"]) == 1
    monkeypatch.setattr("sys.stdin", io.StringIO("fix: one\n\0docs(tools): two\n\0"))
    assert commit_message.main(["-"]) == 0


def test_the_folders_come_from_every_level_of_the_tree() -> None:
    assert {"tools", "hooks", "decisions"} <= commit_message.folders(["HEAD"])


def test_dependabot_scopes_pass() -> None:
    assert commit_message.problems("chore(deps-dev): bump vite from 5.0.0 to 5.1.0\n", set()) == []


def test_every_line_of_a_stored_message_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("fix: a\n\n# a body after all\n\0"))
    assert commit_message.main(["-"]) == 1
    monkeypatch.setattr("sys.stdin", io.StringIO("# 12 wip\nfix: a\n\0"))
    assert commit_message.main(["-"]) == 1


def test_another_comment_character_of_the_editor_is_skipped() -> None:
    message = "fix: a\n\n; Please enter the commit message for your changes.\n"
    assert commit_message.problems(message, set(), ";") == []


def test_the_folders_do_not_depend_on_the_current_folder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(TOOLS)
    assert {"tools", "decisions", "experiments"} <= commit_message.folders(["HEAD"])


def test_only_experiments_with_tests_get_a_run_of_their_own(tmp_path: Path) -> None:
    for name in ("01-probe", "02-set"):
        (tmp_path / "experiments" / name).mkdir(parents=True)
    (tmp_path / "experiments" / "02-set" / "test_build.py").touch()
    (tmp_path / "experiments" / "02-set" / "test_more.py").touch()
    (tmp_path / "experiments" / "03-deep" / "tests").mkdir(parents=True)
    (tmp_path / "experiments" / "03-deep" / "tests" / "test_inner.py").touch()
    assert check.experiments_with_tests(tmp_path) == [
        tmp_path / "experiments" / "02-set",
        tmp_path / "experiments" / "03-deep",
    ]


def test_a_failed_fix_is_not_a_failure_of_the_run() -> None:
    steps = check.fix_steps(["tools/check.py"])
    assert [step.counts for step in steps] == [False, False]


def test_comments_of_yaml_and_toml_are_prose_and_values_are_not() -> None:
    text = (
        'name: "a # b"  # a real comment\n'
        "url: https://example.org/page#part\n"
        "run: |\n"
        "  # a comment of shell inside YAML\n"
        '  [ $# -eq 0 ] && echo "#"\n'
    )
    assert sorted(prose.hash_comments(text)) == [1, 4]


def test_a_reference_to_a_decision_record_in_a_comment_of_yaml_is_reported() -> None:
    lines = prose.hash_comments("on: push  # starts first (decision 0020)\n")
    found = prose.findings(RULES, lines, ".yml")
    assert [m.split(": ")[1] for m in found] == ["reference to a decision record"]


@pytest.mark.parametrize(
    ("path", "text", "comments"),
    [
        ("c.yml", 'key: "esc \\" # inside"  # outside\n', [1]),
        ("c.yml", "key: 'it''s # inside'\n", []),
        ("c.yml", "- name: Check the PR's title  # a comment\n", [1]),
        ("c.yml", "run: echo don't  # a comment\n", [1]),
        ("c.toml", 'pattern = "a\\"b # inside"\n', []),
        ("c.toml", 'text = """\nline # inside\nend"""  # outside\n', [3]),
        ("c.toml", "a = 1#a comment of TOML\n", [1]),
        ("c.yml", "url: https://example.org/#part\n", []),
    ],
)
def test_quotes_decide_what_is_a_comment(path: str, text: str, comments: list[int]) -> None:
    assert sorted(prose.prose_of(path, text)) == comments


def test_python_stubs_are_read_like_python() -> None:
    assert prose.prose_of("typings/lib.pyi", "def f() -> int: ...  # a comment\n") == {
        1: "# a comment"
    }


def test_a_docstring_comes_under_its_declaration_with_the_qualified_name() -> None:
    source = (
        '"""The module."""\n'
        "class Run(Base):\n"
        '    """A run."""\n'
        "    @property\n"
        "    def finish(self) -> None:\n"
        '        """Finish it."""\n'
        "        async def inner(count: int = 1):\n"
        '            """Inside."""\n'
        "if True:\n"
        "    class Bare:\n"
        "        def first(self) -> None:\n"
        '            """First."""\n'
    )
    entries = docs.find_docstrings(ast.parse(source))
    assert [(entry.line, entry.heading) for entry in entries] == [
        (1, "module"),
        (2, "class Run(Base)"),
        (5, "@property def Run.finish(self) -> None"),
        (7, "async def Run.finish.inner(count: int=1)"),
        (11, "def Bare.first(self) -> None"),
    ]


def test_a_block_of_comments_comes_with_the_first_code_line_below_it() -> None:
    source = (
        "def f() -> int:\n"
        "    # One reason\n"
        "    # in two lines.\n"
        "\n"
        "    return compute()\n"
        "    # End of f.\n"
        "# Another block.\n"
        "x = 1\n"
    )
    assert [entry.text for entry in docs.find_comments(source)] == [
        ("# One reason", "# in two lines.", "code: return compute()"),
        ("# End of f.", "code: x = 1"),
        ("# Another block.", "code: x = 1"),
    ]


def test_a_form_feed_does_not_shift_the_lines_of_code() -> None:
    source = "# A.\nx = 1\n\f\n# B.\ny = 2\n"
    assert [entry.text for entry in docs.find_comments(source)] == [
        ("# A.", "code: x = 1"),
        ("# B.", "code: y = 2"),
    ]


def test_a_comment_at_the_end_of_a_line_comes_with_the_code_before_it() -> None:
    source = "# Above.\nlimit = 5  # seconds\n"
    assert [entry.text for entry in docs.find_comments(source)] == [
        ("# Above.", "code: limit = 5  # seconds"),
        ("# seconds", "code: limit = 5"),
    ]


def test_a_line_of_a_string_that_starts_with_a_hash_is_code() -> None:
    source = '# The text has a heading.\nTEXT = """\n# heading\n"""\n# Last.\n'
    assert [entry.text for entry in docs.find_comments(source)] == [
        ("# The text has a heading.", 'code: TEXT = """'),
        ("# Last.",),
    ]


def test_the_listing_of_a_folder_skips_code_and_reports_a_file_that_does_not_parse(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "good.py").write_text(
        '"""Holds the limit."""\n\n# Seconds.\nLIMIT = 5\n\n\ndef f() -> int:\n    return LIMIT\n',
        encoding="utf-8",
    )
    (tmp_path / "broken.py").write_text("def f(:\n", encoding="utf-8")
    assert docs.main([str(tmp_path)]) == 1
    output = capsys.readouterr()
    assert output.out.splitlines()[1:] == [
        "",
        "1 module",
        "    Holds the limit.",
        "",
        "3 comment",
        "    # Seconds.",
        "    code: LIMIT = 5",
    ]
    assert "broken.py" in output.err


def test_a_declared_encoding_is_read_and_a_folder_without_python_files_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "old.py").write_bytes(b"# -*- coding: latin-1 -*-\n# caf\xe9\nx = 1\n")
    (tmp_path / "empty").mkdir()
    assert docs.main([str(tmp_path / "old.py")]) == 0
    assert "# caf\xe9" in capsys.readouterr().out
    assert docs.main([str(tmp_path / "empty")]) == 1
    assert "no Python files" in capsys.readouterr().err
