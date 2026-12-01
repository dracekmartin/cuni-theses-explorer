"""The deployment configuration, the scope and the secrets that a program reads when it starts."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from pydantic import Field, SecretStr

from explorer.config import ConfigModel, load_toml, validate
from explorer.db.connection import DatabaseConfig
from explorer.domain import ConfigurationError, ThesisId
from explorer.harvest.dspace import DspaceConfig
from explorer.models.embedding import Device

CONFIG_VARIABLE = "EXPLORER_CONFIG"
_PREFIX = "EXPLORER_"
# A handle of DSpace, such as 20.500.11956/184050, or the id of a synthetic thesis.
_ID = re.compile(r"\d+(\.\d+)*/\d+|fake-[A-Za-z0-9-]+")


class LoggingConfig(ConfigModel):
    """How a program logs."""

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class ModelsConfig(ConfigModel):
    """Where the models that run in the process compute."""

    device: Device = "cpu"


class DeploymentConfig(ConfigModel):
    """The content of the configuration file of a deployment.

    A relative path in the file counts from the folder of the file. A configuration that
    `load_deployment` returns holds the paths joined to that folder, and its callers use
    them as they are.
    """

    database: DatabaseConfig
    logging: LoggingConfig = LoggingConfig()
    dspace: DspaceConfig = DspaceConfig()
    # A file with the ids of the theses that get texts, chunks and indexes and whose pages
    # the full harvest checks. Without it the scope holds every thesis.
    scope: Path | None = None
    # The folder of the file storage, which holds the texts of theses.
    files: Path | None = None
    # The files of the chunkings that `explorer-batch chunk` fills.
    chunkings: tuple[Path, ...] = ()
    # The files of the index specs whose builds `explorer-batch index build` starts and
    # keeps in step with their chunks.
    index_specs: tuple[Path, ...] = ()
    # The file of the setup that `explorer-api serve` gives to everyone.
    default_setup: Path | None = None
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

    def read_scope(self) -> frozenset[ThesisId] | None:
        """Return the ids in the file of `scope`, or None when the configuration names none.

        The file holds one id per line. Empty lines and lines that start with `#` count for
        nothing. A file that cannot be read, a line that is no id and a file without an id
        are configuration errors.
        """
        path = self.config.scope
        if path is None:
            return None
        try:
            text = path.read_text(encoding="utf-8-sig")
        except OSError as err:
            raise ConfigurationError(f"{path}: cannot read the scope ({err.strerror})") from err
        ids: set[ThesisId] = set()
        for number, line in enumerate(text.splitlines(), start=1):
            value = line.strip()
            if not value or value.startswith("#"):
                continue
            if not _ID.fullmatch(value):
                raise ConfigurationError(f"{path}:{number}: not an id of a thesis")
            ids.add(ThesisId(value))
        if not ids:
            raise ConfigurationError(f"{path}: the scope names no thesis")
        return frozenset(ids)

    def require_files(self) -> Path:
        """Return the folder of `files`, or raise a configuration error when it is not set."""
        if self.config.files is None:
            raise ConfigurationError("the deployment names no folder in files")
        return self.config.files

    def require_default_setup(self) -> Path:
        """Return the file of `default_setup`, or raise ConfigurationError when it is not set."""
        if self.config.default_setup is None:
            raise ConfigurationError("the deployment names no setup in default_setup")
        return self.config.default_setup


def load_deployment(option: Path | None, environment: Mapping[str, str]) -> Deployment:
    """Return the deployment named by the option `--config` or else by `EXPLORER_CONFIG`.

    It joins each relative path of the configuration to the folder of the file and keeps an
    absolute path as it is.
    """
    path = option or _path_from(environment)
    config = load_toml(path, DeploymentConfig)
    return Deployment(_join_paths(config, path.parent), read_secrets(environment))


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


def _join_paths[M: ConfigModel](config: M, folder: Path) -> M:
    # The values decide what a path is, not a list of fields, so a path field added later,
    # also in a table, counts from the folder of the file too.
    update: dict[str, object] = {}
    for name, value in config:
        if isinstance(value, Path):
            update[name] = folder / value
        elif isinstance(value, tuple):
            items = cast("tuple[object, ...]", value)
            paths = [item for item in items if isinstance(item, Path)]
            if len(paths) == len(items):
                update[name] = tuple(folder / path for path in paths)
        elif isinstance(value, ConfigModel):
            update[name] = _join_paths(value, folder)
    return config.model_copy(update=update)
