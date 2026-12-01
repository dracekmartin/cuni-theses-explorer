"""The program explorer-api: `serve` runs the API, `openapi` writes its specification."""

import os
import sys
from pathlib import Path
from typing import Annotated, NoReturn

import typer
import uvicorn
from uvicorn.config import STARTUP_FAILURE

from explorer.deployment import load_deployment
from explorer.domain import ConfigurationError, Unavailable
from explorer.registrations import builtin_registry
from explorer.stopping import EXIT_LATER
from explorer_api.app import specification
from explorer_api.logs import configure_logging
from explorer_api.start import open_app

# From sysexits: the configuration is wrong, and a run without a change of it fails again.
EXIT_CONFIGURATION = 78

# A pretty traceback lists local variables, among them secrets and texts of theses.
app = typer.Typer(no_args_is_help=True, add_completion=False, pretty_exceptions_enable=False)

# Relative to the root of the repository, where the command runs.
SPECIFICATION = Path("apps/explorer-api/openapi.json")


@app.callback()
def start() -> None:
    """The HTTP API of the explorer."""


@app.command("serve")
def serve(
    config: Annotated[
        Path | None,
        typer.Option(help="The deployment configuration, otherwise EXPLORER_CONFIG."),
    ] = None,
    host: Annotated[str, typer.Option(help="The address to listen on.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(min=1, max=65535, help="The port to listen on.")] = 8080,
) -> None:
    """Serve the default setup of the deployment until the process gets SIGTERM or Ctrl+C."""
    deployment = load_deployment(config, os.environ)
    configure_logging(deployment.config.logging)
    with open_app(deployment, builtin_registry()) as application:
        try:
            # Without the configuration of uvicorn its records go through ours, and the line of
            # each request comes from the middleware of the application, not its access log.
            uvicorn.run(application, host=host, port=port, log_config=None, access_log=False)
        except SystemExit as err:
            # uvicorn exits with its own code 3 when it cannot listen, such as on a port that
            # another process holds. It has logged why, and a person has to choose the address.
            if err.code != STARTUP_FAILURE:
                raise
            raise ConfigurationError(f"uvicorn cannot listen on {host}:{port}") from err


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
    """Run the program and turn the failures that its caller reacts to into exit codes."""
    try:
        app()
    except ConfigurationError as err:
        _exit(EXIT_CONFIGURATION, f"configuration error: {err}")
    except Unavailable as err:
        _exit(EXIT_LATER, f"unavailable, run again later: {err}")


def _exit(code: int, message: str) -> NoReturn:
    typer.echo(message, err=True)
    sys.exit(code)
