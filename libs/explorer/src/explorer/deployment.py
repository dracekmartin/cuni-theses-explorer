"""What one deployment serves: its configuration file and its secrets from the environment."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr

from explorer.config import ConfigModel, load_toml, validate
from explorer.db.connection import DatabaseConfig
from explorer.domain import ConfigurationError
from explorer.harvest.dspace import DspaceConfig
from explorer.models.embedding import Device

CONFIG_VARIABLE = "EXPLORER_CONFIG"
_PREFIX = "EXPLORER_"


class LoggingConfig(ConfigModel):
    """How a program logs."""

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class ModelsConfig(ConfigModel):
    """Where the models that run in the process compute."""

    device: Device = "cpu"


class DeploymentConfig(ConfigModel):
    """The content of the configuration file of a deployment."""

    database: DatabaseConfig
    logging: LoggingConfig = LoggingConfig()
    dspace: DspaceConfig = DspaceConfig()
    # Paths relative to the configuration file. The scope is a file with the ids of the
    # theses that get texts, chunks and indexes, without it every thesis gets them.
    scope: Path | None = None
    # The folder of the file storage, which holds the texts of theses.
    files: Path | None = None
    # The files of the chunkings that `explorer-batch chunk` fills.
    chunkings: tuple[Path, ...] = ()
    models: ModelsConfig = ModelsConfig()


class Secrets(ConfigModel):
    """Secrets, each from the environment variable `EXPLORER_` plus its name in capitals."""

    # Without a password libpq would take one from ~/.pgpass.
    database_password: SecretStr = Field(min_length=1)


@dataclass(frozen=True, slots=True)
class Deployment:
    """The configuration and the secrets that a program reads when it starts."""

    config: DeploymentConfig
    secrets: Secrets


def load_deployment(option: Path | None, environment: Mapping[str, str]) -> Deployment:
    """Return the deployment named by the option `--config` or else by `EXPLORER_CONFIG`."""
    path = option or _path_from(environment)
    return Deployment(load_toml(path, DeploymentConfig), read_secrets(environment))


def relative_path(option: Path | None, environment: Mapping[str, str], path: Path) -> Path:
    """Return a path of the configuration, which counts from the folder of its file."""
    return (option or _path_from(environment)).parent / path


def read_secrets(environment: Mapping[str, str]) -> Secrets:
    """Return the secrets, refusing an `EXPLORER_*` variable that no setting knows."""
    known = {_PREFIX + name.upper(): name for name in Secrets.model_fields}
    given = {name for name in environment if name.startswith(_PREFIX)} - {CONFIG_VARIABLE}
    # Only names go into the messages, never the values.
    if unknown := sorted(given - known.keys()):
        raise ConfigurationError(f"unknown environment variables: {', '.join(unknown)}")
    if missing := sorted(known.keys() - given):
        raise ConfigurationError(f"missing environment variables: {', '.join(missing)}")
    content = {field: environment[variable] for variable, field in known.items()}
    return validate(Secrets, content, "environment")


def _path_from(environment: Mapping[str, str]) -> Path:
    value = environment.get(CONFIG_VARIABLE)
    if not value:
        raise ConfigurationError(f"no deployment configuration: use --config or {CONFIG_VARIABLE}")
    return Path(value)
