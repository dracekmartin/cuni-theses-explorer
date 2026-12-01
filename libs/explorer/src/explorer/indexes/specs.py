"""Index specs: what an index build is made from, one TOML file in `config/index-specs/` each.

A spec names an index builder in the registry and gives the parameters of that builder,
such as the chunking whose chunks the index holds and the encoder that embeds them.
"""

from pathlib import Path

from pydantic import ConfigDict, Field

from explorer.config import ConfigModel, load_toml
from explorer.domain import ConfigurationError


class IndexSpec(ConfigModel):
    """An index spec from a file such as `config/index-specs/chunks-1000.bge-m3.toml`.

    Setups name the spec by `name` in the key `index` of a step. The keys other than `name`
    and `builder` are the parameters of the builder, which its factory checks. A build keeps
    the spec it started with, so a spec whose builder or parameters change needs a new name.
    """

    # The factory of the builder checks the other keys, so they stay as they are here.
    model_config = ConfigDict(extra="allow")

    name: str = Field(pattern=r"^[a-z0-9-]+(\.[a-z0-9-]+)*$", max_length=60)
    # The name of an index builder in the registry, such as `index.dense.v1`.
    builder: str = Field(min_length=1)

    @property
    def params(self) -> dict[str, object]:
        """Return the keys of the file other than `name` and `builder`."""
        return dict(self.model_extra or {})


def load_index_spec(path: Path) -> IndexSpec:
    """Return the index spec of a TOML file, which has to be named after the spec."""
    spec = load_toml(path, IndexSpec)
    if path.stem != spec.name:
        raise ConfigurationError(f"{path}: name the file {spec.name}.toml")
    return spec
