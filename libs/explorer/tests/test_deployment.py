from pathlib import Path

import pytest

from explorer.config import load_toml
from explorer.deployment import Deployment, load_deployment, read_secrets
from explorer.domain import ConfigurationError
from explorer.indexes.specs import load_index_spec
from explorer.search.pipeline import SetupFile
from explorer.texts.chunking import load_chunking

_MARKER = "zz-marker-value-zz"
_CONFIG = '[database]\nhost = "db"\nname = "explorer"\nuser = "explorer"\n'


def _config_file(tmp_path: Path, paths: str = "") -> Path:
    path = tmp_path / "deployment.toml"
    path.write_text(paths + _CONFIG, encoding="utf-8")
    return path


def _load_with_scope(tmp_path: Path, text: str) -> Deployment:
    (tmp_path / "corpus.txt").write_text(text, encoding="utf-8")
    config = _config_file(tmp_path, 'scope = "corpus.txt"\n')
    return load_deployment(config, {"EXPLORER_DATABASE_PASSWORD": "x"})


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
    folder = tmp_path / "deployment"
    folder.mkdir()
    absolute = (tmp_path / "a.toml").as_posix()
    paths = f'scope = "corpus.txt"\nfiles = "../data"\nchunkings = ["{absolute}"]\n'
    config = _config_file(folder, paths)
    environment = {"EXPLORER_DATABASE_PASSWORD": "x"}
    for deployment in (
        load_deployment(config, environment),
        load_deployment(None, environment | {"EXPLORER_CONFIG": str(config)}),
    ):
        assert deployment.config.scope == folder / "corpus.txt"
        assert deployment.require_files() == folder / ".." / "data"
        # An absolute path stays as it is.
        assert deployment.config.chunkings == (tmp_path / "a.toml",)


def test_configuration_without_paths_has_no_scope_and_no_files(tmp_path: Path) -> None:
    deployment = load_deployment(_config_file(tmp_path), {"EXPLORER_DATABASE_PASSWORD": "x"})
    assert deployment.read_scope() is None
    assert deployment.config.chunkings == ()
    with pytest.raises(ConfigurationError, match="names no folder in files"):
        deployment.require_files()


def test_configuration_without_a_default_setup_cannot_serve(tmp_path: Path) -> None:
    deployment = load_deployment(_config_file(tmp_path), {"EXPLORER_DATABASE_PASSWORD": "x"})
    with pytest.raises(ConfigurationError, match="names no setup in default_setup"):
        deployment.require_default_setup()


def test_default_setup_of_the_repository_is_a_setup_file() -> None:
    config = Path(__file__).parents[3] / "config" / "deployment" / "dev.toml"
    deployment = load_deployment(config, {"EXPLORER_DATABASE_PASSWORD": "x"})
    setup = load_toml(deployment.require_default_setup(), SetupFile)
    assert setup.name == "bge-m3-dense"


def test_configuration_of_the_repository_names_existing_files() -> None:
    config = Path(__file__).parents[3] / "config" / "deployment" / "dev.toml"
    deployment = load_deployment(config, {"EXPLORER_DATABASE_PASSWORD": "x"})
    scope = deployment.read_scope()
    assert scope is not None
    assert len(scope) == 5029
    assert deployment.config.files is not None
    names = [load_chunking(path).name for path in deployment.config.chunkings]
    assert names == ["sentences_1000", "metadata_cs_en"]
    # The chunking of each index spec is one that `explorer-batch chunk` of the deployment fills.
    specs = [load_index_spec(path) for path in deployment.config.index_specs]
    assert [spec.name for spec in specs] == ["chunks-1000.bge-m3"]
    assert {spec.params["chunking"] for spec in specs} <= set(names)
    # A tuple of texts is no path and stays as it is.
    assert deployment.config.dspace.thesis_collections[0] == "Kvalifikační práce"


def test_whole_university_differs_from_development_in_scope_files_and_database() -> None:
    folder = Path(__file__).parents[3] / "config" / "deployment"
    environment = {"EXPLORER_DATABASE_PASSWORD": "x"}
    development = load_deployment(folder / "dev.toml", environment).config
    whole = load_deployment(folder / "full.toml", environment).config
    assert whole.scope is None
    assert whole.files is not None
    assert whole.files != development.files
    assert whole.database.name != development.database.name
    # The same server with the same limits, and the same harvest, chunks and setup.
    same_server = whole.database.model_copy(update={"name": development.database.name})
    assert same_server == development.database
    assert whole.dspace == development.dspace
    assert whole.chunkings == development.chunkings
    # The whole university lists the spec of dev.toml and then the spec of the metadata chunks.
    assert whole.index_specs[: len(development.index_specs)] == development.index_specs
    specs = [load_index_spec(path) for path in whole.index_specs]
    assert [spec.name for spec in specs] == ["chunks-1000.bge-m3", "metadata-cs-en.bge-m3"]
    chunkings = {load_chunking(path).name for path in whole.chunkings}
    assert {spec.params["chunking"] for spec in specs} <= chunkings
    assert whole.default_setup == development.default_setup
    assert whole.models == development.models


def test_empty_lines_and_comments_of_the_scope_count_for_nothing(tmp_path: Path) -> None:
    deployment = _load_with_scope(tmp_path, "# corpus\n20.500.11956/1\n\nfake-0002\n  \n")
    assert deployment.read_scope() == {"20.500.11956/1", "fake-0002"}


def test_line_of_the_scope_that_is_no_id_names_its_number(tmp_path: Path) -> None:
    deployment = _load_with_scope(tmp_path, "fake-0001\nNázev práce\n")
    with pytest.raises(ConfigurationError, match=r"corpus.txt:2: not an id"):
        deployment.read_scope()


def test_scope_without_an_id_is_refused(tmp_path: Path) -> None:
    deployment = _load_with_scope(tmp_path, "# nothing\n")
    with pytest.raises(ConfigurationError, match="names no thesis"):
        deployment.read_scope()


def test_missing_scope_file_is_a_configuration_error(tmp_path: Path) -> None:
    config = _config_file(tmp_path, 'scope = "missing.txt"\n')
    deployment = load_deployment(config, {"EXPLORER_DATABASE_PASSWORD": "x"})
    with pytest.raises(ConfigurationError, match="cannot read the scope"):
        deployment.read_scope()
