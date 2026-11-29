"""Reference outputs of the encoders in this package, one JSON file per registered name.

This is the boundary module for the files in `reference_outputs/`: only it reads and writes
them.
"""

import json
from importlib.resources import files
from pathlib import Path
from typing import cast

from explorer.config import validate
from explorer.domain import ConfigurationError
from explorer.models.embedding import EmbeddingProvider
from explorer.models.reference import ReferenceOutputs, check_reference_outputs

FOLDER = Path(str(files("explorer_models_local") / "reference_outputs"))
"""The folder `reference_outputs/` of the package, in the source tree when installed editable."""


class StoredReference(ReferenceOutputs):
    """Reference outputs with the model and the revision that computed them."""

    model: str
    revision: str


def stored_names() -> tuple[str, ...]:
    """Return the sorted names of the encoders that have reference outputs."""
    return tuple(sorted(path.stem for path in FOLDER.glob("*.json")))


def read_reference(name: str, folder: Path | None = None) -> StoredReference:
    """Return the reference outputs stored for the encoder `name`, in `folder` or in `FOLDER`.

    Raises:
        ConfigurationError: The file cannot be read, is not a JSON object, or does not fit
            `StoredReference`.
    """
    path = (folder or FOLDER) / f"{name}.json"
    try:
        content: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise ConfigurationError(f"{path}: cannot read the reference outputs ({err})") from err
    if not isinstance(content, dict):
        raise ConfigurationError(f"{path}: the reference outputs are not a JSON object")
    # The keys of a JSON object are strings, which isinstance cannot tell pyright.
    return validate(StoredReference, cast("dict[str, object]", content), str(path))


def write_reference(name: str, reference: StoredReference, folder: Path | None = None) -> Path:
    """Write `reference` to `<name>.json` in `folder` or in `FOLDER` and return its path."""
    path = (folder or FOLDER) / f"{name}.json"
    # One vector per line keeps a refresh readable in a diff.
    lines = [
        "{",
        f'  "model": {json.dumps(reference.model)},',
        f'  "revision": {json.dumps(reference.revision)},',
        '  "outputs": [',
        ",\n".join(
            f"    {json.dumps(output.model_dump(), ensure_ascii=False)}"
            for output in reference.outputs
        ),
        "  ]",
        "}",
    ]
    # Without newline, Windows would write CRLF, and the file would differ from a refresh on Linux.
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def check_stored_reference(
    encoder: EmbeddingProvider, name: str, model: str, revision: str
) -> None:
    """Raise `ConfigurationError` when `encoder` no longer matches the file of `name`.

    It fails when the file is missing or invalid, names another model than `model` at
    `revision`, or `encoder` no longer gives its outputs. The comparison of `model` and
    `revision` fails a new revision before a refresh, even when its vectors still match.
    """
    stored = read_reference(name)
    source = f"reference outputs of {name}"
    if (stored.model, stored.revision) != (model, revision):
        raise ConfigurationError(
            f"{source}: stored for {stored.model} at {stored.revision}, "
            f"the encoder loads {model} at {revision}"
        )
    check_reference_outputs(encoder, stored, source)
