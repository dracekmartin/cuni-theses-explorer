"""Replaceable parts of the core under names with a version.

Setups and index specs name a part, such as `embed.fake-hash.v1`, never an import path.
`explorer.registrations` adds the parts of the core, and installed packages announce their
own by an entry point in the group `explorer.<kind>`, which the registry imports only when
a part is built.
"""

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from importlib.metadata import EntryPoint, entry_points
from typing import Protocol, cast

from explorer.config import ConfigModel, validate
from explorer.domain import ConfigurationError

_NAME = re.compile(r"[a-z0-9-]+(\.[a-z0-9-]+)*\.v[1-9][0-9]*")


class Need(StrEnum):
    """What a part needs to run, so that its tests carry the marker of the same name."""

    DB = "db"
    MODEL = "model"


@dataclass(frozen=True, slots=True, eq=False)
class Kind[T]:
    """A kind of part with one interface, such as embedding models, defined next to it.

    Two kinds are equal only when they are the same object, so a name used twice does not
    mix the parts of two interfaces.
    """

    name: str


@dataclass(frozen=True, slots=True)
class Factory[T, P: ConfigModel]:
    """Builds one part from the model of its parameters."""

    params_model: type[P]
    build: Callable[[P], T]
    contract_params: P
    needs: frozenset[Need] = frozenset()
    # A fake model for tests and demonstrations, which the API refuses to serve.
    fake: bool = False

    def check(self, params: Mapping[str, object], source: str) -> P:
        """Return the parameters checked against the model, with defaults filled in."""
        return validate(self.params_model, params, source)

    def create(self, params: Mapping[str, object], source: str) -> T:
        """Return the part built from checked parameters."""
        return self.build(self.check(params, source))

    def create_with_contract_params(self) -> T:
        """Return the part built with its configuration for the contract suite."""
        return self.build(self.contract_params)


class AnyFactory[T](Protocol):
    """A factory of a kind, whatever the model of its parameters."""

    @property
    def needs(self) -> frozenset[Need]:
        """Return what the part needs to run."""
        ...

    @property
    def fake(self) -> bool:
        """Return whether the part is a fake model."""
        ...

    def check(self, params: Mapping[str, object], source: str) -> ConfigModel:
        """Return the parameters checked against the model, with defaults filled in."""
        ...

    def create(self, params: Mapping[str, object], source: str) -> T:
        """Return the part built from checked parameters."""
        ...

    def create_with_contract_params(self) -> T:
        """Return the part built with its configuration for the contract suite."""
        ...


@dataclass(frozen=True, slots=True)
class Registration[T]:
    """One name in the registry, known without importing the code of the part."""

    kind: Kind[T]
    name: str
    needs: frozenset[Need]
    fake: bool
    load: Callable[[], AnyFactory[T]]


class Registry:
    """The names of the parts, each with its kind and its factory."""

    def __init__(self) -> None:
        self._registrations: dict[str, Registration[object]] = {}

    def add[T](self, kind: Kind[T], name: str, factory: AnyFactory[T]) -> None:
        """Register a part of the core under a name."""
        self._put(Registration(kind, name, factory.needs, factory.fake, lambda: factory))

    def add_entry_points[T](self, kind: Kind[T]) -> None:
        """Register the parts that installed packages announce for a kind."""
        for point in entry_points(group=f"explorer.{kind.name}"):
            # Such a part runs a model in the process, and only its tests may import torch.
            needs = frozenset({Need.MODEL})
            load = partial(_load_entry_point, kind, point)
            self._put(Registration(kind, point.name, needs, fake=False, load=load))

    def get[T](self, kind: Kind[T], name: str) -> Registration[T]:
        """Return the registration of a name, which has to be of the given kind."""
        found = self._registrations.get(name)
        if found is None:
            raise ConfigurationError(f"unknown {kind.name} {name!r}")
        if found.kind != kind:
            raise ConfigurationError(f"{name!r} is a {found.kind.name}, not a {kind.name}")
        # The kind was compared above, so the registration builds parts of this kind.
        return cast("Registration[T]", found)

    def names(self, kind: Kind[object]) -> tuple[str, ...]:
        """Return the sorted names of a kind."""
        return tuple(sorted(r.name for r in self._registrations.values() if r.kind == kind))

    def _put[T](self, registration: Registration[T]) -> None:
        if not _NAME.fullmatch(registration.name):
            raise ValueError(
                f"a name needs a version, such as embed.fake-hash.v1: {registration.name!r}"
            )
        if registration.name in self._registrations:
            raise ValueError(f"{registration.name!r} is registered twice")
        # A registration only reads its type, but pyright sees a dataclass as invariant.
        self._registrations[registration.name] = cast("Registration[object]", registration)


def _load_entry_point[T](kind: Kind[T], point: EntryPoint) -> AnyFactory[T]:
    loaded: object = point.load()
    if not isinstance(loaded, Factory):
        raise TypeError(f"the entry point {point.value} of {kind.name} is not a Factory")
    # The registration promised both before the import, and the API trusts it.
    if loaded.fake or not loaded.needs <= {Need.MODEL}:
        raise TypeError(f"the entry point {point.value} is a fake or needs more than a model")
    # The package that announces the entry point promises the kind of its group.
    return cast("AnyFactory[T]", loaded)
