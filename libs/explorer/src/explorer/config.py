"""The base of every configuration model and the reading of configuration files.

This is the boundary module for configuration files: only it reads them from disk.
"""

import collections.abc
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import get_args, get_origin

from pydantic import BaseModel, ConfigDict, ValidationError

from explorer.domain import ConfigurationError

# A loaded configuration never changes, and these types could change after loading.
_MUTABLE: tuple[object, ...] = (
    list,
    set,
    dict,
    collections.abc.Sequence,
    collections.abc.MutableSequence,
    collections.abc.Set,
    collections.abc.MutableSet,
    collections.abc.Mapping,
    collections.abc.MutableMapping,
)


class ConfigModel(BaseModel):
    """Base of every configuration model: an unknown key is an error, and a model never changes.

    A list is a tuple and a set a frozenset. A field of a type that can change, such as
    a list, a dict or a mapping, stops the definition of the model with a TypeError.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: object) -> None:
        """Refuse fields whose values could change after loading."""
        super().__pydantic_init_subclass__(**kwargs)
        for name, field in cls.model_fields.items():
            if _can_change(field.annotation):
                raise TypeError(f"{cls.__name__}.{name}: use a tuple or a frozenset")


def validate[M: ConfigModel](model: type[M], content: Mapping[str, object], source: str) -> M:
    """Return the content checked against a model, or raise one error that lists every problem."""
    try:
        return model.model_validate(content)
    except ValidationError as err:
        # The message of pydantic repeats the input values, and an error can end up in a log.
        raise ConfigurationError(_describe(source, err)) from None


def load_toml[M: ConfigModel](path: Path, model: type[M]) -> M:
    """Return a TOML file checked against a model."""
    try:
        # An editor on Windows may start the file with a byte order mark, which TOML refuses.
        text = path.read_text(encoding="utf-8-sig")
    except OSError as err:
        raise ConfigurationError(f"{path}: cannot read the file ({err.strerror})") from err
    except UnicodeDecodeError as err:
        raise ConfigurationError(f"{path}: not UTF-8 at byte {err.start}") from err
    try:
        content = tomllib.loads(text)
    except tomllib.TOMLDecodeError as err:
        raise ConfigurationError(f"{path}: {err}") from err
    return validate(model, content, str(path))


def _can_change(annotation: object) -> bool:
    if annotation in _MUTABLE or get_origin(annotation) in _MUTABLE:
        return True
    return any(_can_change(argument) for argument in get_args(annotation))


def _describe(source: str, err: ValidationError) -> str:
    lines = [f"{source}: {err.error_count()} problem(s)"]
    for error in err.errors(include_url=False, include_context=False, include_input=False):
        location = ".".join(str(part) for part in error["loc"]) or "(whole file)"
        lines.append(f"  {location}: {error['msg']}")
    return "\n".join(lines)
