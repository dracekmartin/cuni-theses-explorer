import json
from dataclasses import fields
from pathlib import Path
from typing import Any

from explorer_search.api import Hit

_SPECIFICATION = Path(__file__).parents[2] / "explorer-api" / "openapi.json"


def _specification() -> dict[str, Any]:
    return json.loads(_SPECIFICATION.read_text(encoding="utf-8"))


def test_client_reads_only_fields_that_the_api_always_sends() -> None:
    schemas = _specification()["components"]["schemas"]
    assert {field.name for field in fields(Hit)} <= set(schemas["ThesisHit"]["required"])
    assert "theses" in schemas["SearchResponse"]["required"]


def test_client_sends_parameters_that_the_api_takes() -> None:
    parameters = _specification()["paths"]["/v1/search"]["get"]["parameters"]
    assert {"q", "limit"} <= {parameter["name"] for parameter in parameters}
