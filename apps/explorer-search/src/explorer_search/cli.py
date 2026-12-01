"""The program `explorer-search`, which prints the theses that the API finds for a query.

It reads no configuration: the address of the API comes only from the option `--api`. It
ends with 2 when the address or the query is wrong, with 75 when the API does not answer,
so a script can try again later, and with 1 when the API answers in a form it does not read.
"""

import io
import sys
from typing import Annotated, cast

import httpx2
import typer

from explorer_search.api import ApiUnavailable, Hit, QueryRefused, UnknownAnswer, search

_DEFENCE = {"O": "defended", "N": "not defended", "U": "recognized"}
_PASSING_FAILURE = 75


def create_app(transport: httpx2.BaseTransport | None = None) -> typer.Typer:
    """Return the program, which calls the API through `transport`, or the network with None."""
    app = typer.Typer(pretty_exceptions_enable=False, add_completion=False)

    @app.command()
    def run(
        query: Annotated[str, typer.Argument(help="The text to search for.")],
        *,
        limit: Annotated[int, typer.Option(min=1, max=100, help="The most theses to print.")] = 10,
        api: Annotated[str, typer.Option(help="The address of the API.")] = (
            "http://localhost:8080"
        ),
        as_json: Annotated[
            bool, typer.Option("--json", help="Print the answer of the API unchanged.")
        ] = False,
    ) -> None:
        """Print the theses that the API finds for the query, best first."""
        _check_address(api)
        try:
            answer = search(api, query, limit, transport)
        except QueryRefused as error:
            typer.echo(f"The API refused the query: {error}", err=True)
            raise typer.Exit(2) from None
        except ApiUnavailable as error:
            typer.echo(f"The API at {api} does not answer: {error}", err=True)
            raise typer.Exit(_PASSING_FAILURE) from None
        except UnknownAnswer as error:
            typer.echo(f"The API at {api} answered in an unknown form: {error}", err=True)
            raise typer.Exit(1) from None
        if as_json:
            typer.echo(answer.body, nl=False)
            return
        if not answer.hits:
            typer.echo("No thesis found.")
        for number, hit in enumerate(answer.hits, start=1):
            typer.echo(format_hit(number, hit))

    return app


def format_hit(number: int, hit: Hit) -> str:
    """Return the lines on one thesis: its rank and title, its details, its link to DSpace.

    The details leave out what the thesis lacks, and a thesis that lacks them all has no
    line of details. For example:

        1. Ukládání energie do baterií
           Testová, Alena · 2024 · Fakulta zkušebních věd · diplomová práce, defended
           https://dspace.fake.test/handle/fake-0001
    """
    kind = ", ".join(
        part
        for part in (hit.thesis_type, _DEFENCE.get(hit.defence_status or "", hit.defence_status))
        if part
    )
    details = [
        "; ".join(hit.authors),
        "" if hit.year is None else str(hit.year),
        hit.faculty or "",
        kind,
    ]
    lines = [f"{number}. {hit.title or '(no title)'}"]
    if shown := " · ".join(part for part in details if part):
        lines.append(f"   {shown}")
    lines.append(f"   {hit.dspace_url}")
    return "\n".join(lines)


def _check_address(api: str) -> None:
    # A wrong address would end with 75 like an API that is down, and a script would run the
    # program again and again.
    url = httpx2.URL(api)
    wrong_port = url.port is not None and not 0 < url.port < 65536
    if url.scheme not in ("http", "https") or not url.host or wrong_port:
        raise typer.BadParameter(
            "give an address such as http://localhost:8080", param_hint="--api"
        )


def main() -> None:
    """Run the program with the arguments of the command line."""
    # Output to a pipe on Windows uses the code page of the system, which can lack letters
    # such as č, and a title with one would end the program with an error.
    if isinstance(sys.stdout, io.TextIOWrapper):
        cast("io.TextIOWrapper[io.BufferedWriter]", sys.stdout).reconfigure(encoding="utf-8")
    create_app()()
