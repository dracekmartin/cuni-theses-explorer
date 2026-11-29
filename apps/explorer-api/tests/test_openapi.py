from pathlib import Path

from typer.testing import CliRunner

from explorer_api.app import specification
from explorer_api.cli import app

_STORED = Path(__file__).parents[1] / "openapi.json"


def test_stored_specification_equals_the_code() -> None:
    assert _STORED.read_bytes() == specification().encode(), (
        "apps/explorer-api/openapi.json differs from the code, run `uv run explorer-api openapi`"
        " from the root of the repository"
    )


def test_command_openapi_writes_the_specification(tmp_path: Path) -> None:
    output = tmp_path / "openapi.json"
    result = CliRunner().invoke(app, ["openapi", "--output", str(output)])
    assert result.exit_code == 0, result.output
    assert output.read_bytes() == specification().encode()


def test_command_openapi_refuses_a_missing_folder(tmp_path: Path) -> None:
    output = tmp_path / "fake-missing" / "openapi.json"
    result = CliRunner().invoke(app, ["openapi", "--output", str(output)])
    assert result.exit_code == 2
    assert not output.exists()
