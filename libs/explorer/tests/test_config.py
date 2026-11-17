from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import Field, ValidationError, create_model

from explorer.config import ConfigModel, load_toml, validate
from explorer.domain import ConfigurationError


class Sample(ConfigModel):
    name: str
    depth: int = Field(default=10, ge=1)
    tags: tuple[str, ...] = ()


def test_defaults_are_filled_in() -> None:
    assert validate(Sample, {"name": "a"}, "sample.toml") == Sample(name="a", depth=10, tags=())


def test_unknown_key_is_an_error() -> None:
    with pytest.raises(ConfigurationError, match="dpeth"):
        validate(Sample, {"name": "a", "dpeth": 5}, "sample.toml")


def test_every_problem_is_reported_at_once() -> None:
    with pytest.raises(ConfigurationError) as caught:
        validate(Sample, {"depth": 0, "extra": 1}, "sample.toml")
    message = str(caught.value)
    assert "sample.toml: 3 problem(s)" in message
    assert "  name:" in message
    assert "  depth:" in message
    assert "  extra:" in message


def test_message_does_not_repeat_the_input_values() -> None:
    marker = "zz-input-value-zz"
    with pytest.raises(ConfigurationError) as caught:
        validate(Sample, {"name": "a", "depth": marker, marker: 1}, "sample.toml")
    assert "depth" in str(caught.value)
    assert marker not in str(caught.value).replace(f"  {marker}:", "")
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__


def test_loaded_configuration_cannot_change() -> None:
    sample = validate(Sample, {"name": "a"}, "sample.toml")
    with pytest.raises(ValidationError):
        sample.name = "b"


def test_toml_file_is_read(tmp_path: Path) -> None:
    path = tmp_path / "sample.toml"
    path.write_text('name = "a"\ntags = ["x", "y"]\n', encoding="utf-8")
    assert load_toml(path, Sample) == Sample(name="a", tags=("x", "y"))


def test_syntax_error_names_the_file_and_the_line(tmp_path: Path) -> None:
    path = tmp_path / "sample.toml"
    path.write_text('name = "a"\ndepth =\n', encoding="utf-8")
    with pytest.raises(ConfigurationError, match=r"sample\.toml: .*line 2"):
        load_toml(path, Sample)


def test_missing_file_is_a_configuration_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="cannot read the file"):
        load_toml(tmp_path / "missing.toml", Sample)


def test_file_in_another_encoding_is_a_configuration_error(tmp_path: Path) -> None:
    path = tmp_path / "sample.toml"
    path.write_bytes('name = "řada"\n'.encode("cp1250"))
    with pytest.raises(ConfigurationError, match="not UTF-8 at byte 8"):
        load_toml(path, Sample)


def test_byte_order_mark_is_accepted(tmp_path: Path) -> None:
    path = tmp_path / "sample.toml"
    path.write_text('name = "a"\n', encoding="utf-8-sig")
    assert load_toml(path, Sample).name == "a"


@pytest.mark.parametrize(
    "annotation",
    [
        list[str],
        dict[str, int],
        set[str],
        Mapping[str, int],
        tuple[list[str], ...],
        list[str] | None,
    ],
)
def test_field_whose_value_could_change_is_refused(annotation: object) -> None:
    with pytest.raises(TypeError, match="use a tuple or a frozenset"):
        create_model("Changing", __base__=ConfigModel, values=(cast("Any", annotation), None))
