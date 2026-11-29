"""The program explorer-api, whose command `openapi` writes the specification of the API."""

from pathlib import Path
from typing import Annotated

import typer

from explorer_api.app import specification

# A pretty traceback lists local variables, among them secrets and texts of theses.
app = typer.Typer(no_args_is_help=True, add_completion=False, pretty_exceptions_enable=False)

# Relative to the root of the repository, where the command runs.
SPECIFICATION = Path("apps/explorer-api/openapi.json")


@app.callback()
def start() -> None:
    """The HTTP API of the explorer."""


@app.command("openapi")
def write_openapi(
    output: Annotated[Path, typer.Option(help="Where to write the specification.")] = SPECIFICATION,
) -> None:
    """Write the OpenAPI specification that the repository keeps, after a change of the API."""
    if not output.parent.is_dir():
        raise typer.BadParameter(
            f"{output.parent} does not exist, run the command from the root of the repository"
        )
    # LF on every system, so the file has the same bytes as the specification from the code.
    output.write_text(specification(), encoding="utf-8", newline="\n")
    typer.echo(f"wrote {output}")


def main() -> None:
    """Run the program."""
    app()
