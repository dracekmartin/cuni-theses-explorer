"""Print the docstrings and comments of Python files without the rest of the code.

The listing holds only what a reader who has not seen the code learns from the
documentation, and the author of a change reads it in place of the diff. Each docstring
comes under the declaration that it documents, such as the signature of a function.
A comment comes with the line of code that it explains: the code before it when the
comment ends a line, or else the first line of code below it. Comments with the same
indentation on consecutive lines of their own form one entry. A folder stands for every
Python file in it and in its subfolders.

    docs.py FILE_OR_FOLDER...
"""

import argparse
import ast
import io
import sys
import tokenize
from dataclasses import dataclass
from pathlib import Path

Definition = ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef


@dataclass(frozen=True, slots=True)
class Entry:
    """A docstring or a block of comments, under a heading with its line in the file.

    The heading of a docstring is the declaration that it documents, such as
    `def Run.finish(self) -> None`, and the line is that of `def` or `class`.
    """

    line: int
    heading: str
    text: tuple[str, ...]


def find_docstrings(tree: ast.Module) -> list[Entry]:
    """Return the docstrings of a module and of its classes and functions, nested ones too.

    The heading of a module docstring is `module`. The name in the declaration of a nested
    class or function starts with the names of the classes and functions around it, joined
    by dots, and decorators come before it, as in `@property def Run.size(self) -> int`.
    """
    found: list[Entry] = []
    text = ast.get_docstring(tree)
    if text is not None:
        found.append(Entry(tree.body[0].lineno, "module", tuple(text.splitlines())))
    _add_docstrings(tree, "", found)
    return found


def _add_docstrings(node: ast.AST, prefix: str, found: list[Entry]) -> None:
    for child in ast.iter_child_nodes(node):
        if not isinstance(child, Definition):
            # A definition inside a block such as `if TYPE_CHECKING:` is named as if the
            # block were not there.
            _add_docstrings(child, prefix, found)
            continue
        name = prefix + child.name
        text = ast.get_docstring(child)
        if text is not None:
            found.append(
                Entry(child.lineno, _format_declaration(child, name), tuple(text.splitlines()))
            )
        _add_docstrings(child, f"{name}.", found)


def _format_declaration(node: Definition, name: str) -> str:
    decorators = "".join(f"@{ast.unparse(decorator)} " for decorator in node.decorator_list)
    if isinstance(node, ast.ClassDef):
        bases = ", ".join(ast.unparse(base) for base in [*node.bases, *node.keywords])
        return f"{decorators}class {name}" + (f"({bases})" if bases else "")
    keyword = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    returns = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    return f"{decorators}{keyword} {name}({ast.unparse(node.args)}){returns}"


def find_comments(source: str) -> list[Entry]:
    """Return the comments of a Python source, each entry ending with the code it explains.

    The last line of an entry is `code: ` and the code line without its indentation.
    A comment at the end of the file, with no code below it, has no such line.
    """
    tokens = [
        token
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT
    ]
    # Taken from the tokens, because a line inside a string may start with # and is code.
    own_rows = {token.start[0] for token in tokens if not _find_code_before(token)}
    # Only at line ends, as tokenize counts. str.splitlines also splits at a form feed.
    lines = source.split("\n")
    found: list[Entry] = []
    index = 0
    while index < len(tokens):
        first = tokens[index]
        if code := _find_code_before(first):
            found.append(Entry(first.start[0], "comment", (first.string, f"code: {code}")))
            index += 1
            continue
        block = [first.string]
        row = first.start[0]
        while index + 1 < len(tokens):
            following = tokens[index + 1]
            if following.start != (row + 1, first.start[1]) or _find_code_before(following):
                break
            index, row = index + 1, row + 1
            block.append(following.string)
        below = next(
            (
                line.strip()
                for number, line in enumerate(lines[row:], start=row + 1)
                if line.strip() and number not in own_rows
            ),
            None,
        )
        if below is not None:
            block.append(f"code: {below}")
        found.append(Entry(first.start[0], "comment", tuple(block)))
        index += 1
    return found


def _find_code_before(token: tokenize.TokenInfo) -> str:
    return token.line[: token.start[1]].strip()


def find_documentation(source: str) -> list[Entry]:
    """Return the docstrings and comments of a Python source, ordered by line."""
    return sorted(find_docstrings(ast.parse(source)) + find_comments(source), key=lambda e: e.line)


def format_listing(path: str, entries: list[Entry]) -> str:
    """Return the listing of one file as text: its path, then each entry under its heading."""
    lines = [path]
    for entry in entries:
        lines += ["", f"{entry.line} {entry.heading}"]
        lines += [f"    {line}" if line else "" for line in entry.text]
    return "\n".join(lines)


def find_python_files(paths: list[Path]) -> list[Path]:
    """Return the named files, with each folder replaced by the Python files in its whole tree.

    The files of a folder are sorted, and the named paths keep their order.
    """
    files: list[Path] = []
    for path in paths:
        files += sorted(path.rglob("*.py")) if path.is_dir() else [path]
    return files


def main(argv: list[str]) -> int:
    """Print the listing of each named file and folder, return 1 if one could not be listed."""
    parser = argparse.ArgumentParser(description="Print docstrings and comments without code.")
    parser.add_argument("paths", nargs="+", type=Path, help="Python files or folders")
    options = parser.parse_args(argv)
    if isinstance(sys.stdout, io.TextIOWrapper):
        # Otherwise output into a pipe on Windows uses the code page of the system, and
        # a character outside it stops the listing with an error.
        sys.stdout.reconfigure(encoding="utf-8")
    status = 0
    for path in options.paths:
        if path.is_dir() and not find_python_files([path]):
            print(f"{path.as_posix()}: no Python files", file=sys.stderr)
            status = 1
    listings: list[str] = []
    for path in find_python_files(options.paths):
        try:
            # tokenize.open follows a declared encoding of the file, as Python does.
            with tokenize.open(path) as file:
                entries = find_documentation(file.read())
        except (OSError, ValueError, SyntaxError, tokenize.TokenError) as err:
            print(f"{path.as_posix()}: {err}", file=sys.stderr)
            status = 1
            continue
        listings.append(format_listing(path.as_posix(), entries))
    if listings:
        print("\n\n".join(listings))
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
