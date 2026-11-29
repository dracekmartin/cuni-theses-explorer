from pathlib import Path

import pytest

from explorer.deployment import load_deployment, read_secrets, relative_path
from explorer.domain import ConfigurationError
from explorer.texts.chunking import load_chunking

_MARKER = "zz-marker-value-zz"
_CONFIG = '[database]\nhost = "db"\nname = "explorer"\nuser = "explorer"\n'


def _config_file(tmp_path: Path) -> Path:
    path = tmp_path / "deployment.toml"
    path.write_text(_CONFIG, encoding="utf-8")
    return path


def test_password_comes_from_its_variable() -> None:
    secrets = read_secrets({"EXPLORER_DATABASE_PASSWORD": _MARKER, "PATH": "x"})
    assert secrets.database_password.get_secret_value() == _MARKER
    assert _MARKER not in repr(secrets)


def test_unknown_variable_with_the_prefix_is_named_without_its_value() -> None:
    environment = {"EXPLORER_DATABASE_PASSWORD": "x", "EXPLORER_DATBASE_PASSWORD": _MARKER}
    with pytest.raises(ConfigurationError, match="unknown environment variables") as caught:
        read_secrets(environment)
    assert "EXPLORER_DATBASE_PASSWORD" in str(caught.value)
    assert _MARKER not in str(caught.value)


def test_missing_password_is_named() -> None:
    with pytest.raises(
        ConfigurationError, match="missing environment variables: EXPLORER_DATABASE_PASSWORD"
    ):
        read_secrets({})


def test_empty_password_is_a_configuration_error() -> None:
    with pytest.raises(ConfigurationError, match="database_password"):
        read_secrets({"EXPLORER_DATABASE_PASSWORD": ""})


def test_option_takes_precedence_over_the_variable(tmp_path: Path) -> None:
    environment = {
        "EXPLORER_CONFIG": str(tmp_path / "missing.toml"),
        "EXPLORER_DATABASE_PASSWORD": "x",
    }
    deployment = load_deployment(_config_file(tmp_path), environment)
    assert deployment.config.database.host == "db"
    assert deployment.config.logging.level == "INFO"


def test_variable_names_the_configuration_without_the_option(tmp_path: Path) -> None:
    environment = {
        "EXPLORER_CONFIG": str(_config_file(tmp_path)),
        "EXPLORER_DATABASE_PASSWORD": "x",
    }
    assert load_deployment(None, environment).config.database.name == "explorer"


def test_models_compute_on_the_cpu_unless_the_file_says_otherwise(tmp_path: Path) -> None:
    environment = {"EXPLORER_DATABASE_PASSWORD": "x"}
    assert load_deployment(_config_file(tmp_path), environment).config.models.device == "cpu"
    path = tmp_path / "gpu.toml"
    path.write_text(_CONFIG + '[models]\ndevice = "cuda"\n', encoding="utf-8")
    assert load_deployment(path, environment).config.models.device == "cuda"


def test_unknown_device_is_a_configuration_error(tmp_path: Path) -> None:
    path = tmp_path / "tpu.toml"
    path.write_text(_CONFIG + '[models]\ndevice = "tpu"\n', encoding="utf-8")
    with pytest.raises(ConfigurationError, match=r"models\.device"):
        load_deployment(path, {"EXPLORER_DATABASE_PASSWORD": "x"})


def test_no_configuration_is_a_configuration_error() -> None:
    with pytest.raises(ConfigurationError, match="use --config or EXPLORER_CONFIG"):
        load_deployment(None, {"EXPLORER_DATABASE_PASSWORD": "x"})


def test_paths_count_from_the_folder_of_the_configuration(tmp_path: Path) -> None:
    config = tmp_path / "deployment" / "dev.toml"
    environment = {"EXPLORER_CONFIG": str(tmp_path / "other.toml")}
    assert relative_path(config, environment, Path("corpus.txt")) == config.parent / "corpus.txt"
    assert relative_path(None, environment, Path("corpus.txt")) == tmp_path / "corpus.txt"


def test_configuration_of_the_repository_names_existing_files() -> None:
    config = Path(__file__).parents[3] / "config" / "deployment" / "dev.toml"
    deployment = load_deployment(config, {"EXPLORER_DATABASE_PASSWORD": "x"})
    scope = deployment.config.scope
    assert scope is not None
    assert relative_path(config, {}, scope).is_file()
    assert deployment.config.files is not None
    names = [
        load_chunking(relative_path(config, {}, path)).name for path in deployment.config.chunkings
    ]
    assert names == ["sentences_1000"]
