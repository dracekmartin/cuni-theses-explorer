"""Requests that Schemathesis generates from the specification of the app, over test-db.

Schemathesis 4.34 leaves some types open: `SchemathesisConfig.from_dict` takes a `dict`
without types, `parametrize` returns a decorator without types, and `call_and_validate`
names `Case` without its type argument. Only this module calls Schemathesis, so only this
module turns those reports off. The type of a case of OpenAPI exists only for type
checkers, so the module imports it only for them.
"""
# pyright: reportUnknownMemberType=false, reportUntypedFunctionDecorator=false

from collections.abc import Generator
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import schemathesis
from schemathesis import BaseSchema
from schemathesis.config import SchemathesisConfig

from explorer.db.connection import DatabaseConfig
from explorer.deployment import Deployment, DeploymentConfig, Secrets
from explorer.domain import InvalidRequest
from explorer.harvest.dspace import DspaceConfig
from explorer.registrations import builtin_registry
from explorer.search.safety import check_query
from explorer.testing.corpus import SyntheticCorpus
from explorer.testing.corpus_setup import write_corpus_setup
from explorer.testing.database import TEST_PASSWORD
from explorer_api.start import open_app

if TYPE_CHECKING:
    from schemathesis.specs.openapi.schemas import OpenApiCase

# A query that the schema allows can still fail the query safety check, such as one of
# spaces only, and the specification gives 400 for it. Schemathesis cannot tell that query
# from others, so the test checks the reason of each 400 itself.
_CONFIG = SchemathesisConfig.from_dict(
    {"checks": {"positive_data_acceptance": {"expected-statuses": ["2xx", "400"]}}}
)


@pytest.fixture
def api_schema(database: DatabaseConfig, tmp_path: Path) -> Generator[BaseSchema]:
    SyntheticCorpus(database, tmp_path / "files").update()
    config = DeploymentConfig(
        database=database,
        default_setup=write_corpus_setup(tmp_path),
        dspace=DspaceConfig(url="https://dspace.fake.test"),
    )
    deployment = Deployment(config, Secrets(database_password=TEST_PASSWORD))
    with open_app(deployment, builtin_registry(), allow_fake_parts=True) as app:
        yield schemathesis.openapi.from_asgi("/openapi.json", app, config=_CONFIG)


schema = schemathesis.pytest.from_fixture("api_schema")


@pytest.mark.db
@schema.parametrize()
def test_generated_request_gets_an_answer_that_the_specification_describes(
    case: "OpenApiCase",
) -> None:
    response = case.call_and_validate()
    if response.status_code == 400:
        # Only a query that the safety check refuses may get 400, so an API that refused
        # any other query fails here.
        with pytest.raises(InvalidRequest):
            check_query(str(case.query["q"]))
