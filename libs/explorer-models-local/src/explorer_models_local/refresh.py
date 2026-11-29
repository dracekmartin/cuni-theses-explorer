"""Compute the reference outputs of BGE-M3 again on the CPU.

Run `python -m explorer_models_local.refresh` only after a deliberate change of the model,
its revision or the libraries that run it, and build the index builds with the old vectors
again.
"""

import sys
from pathlib import Path

from explorer.models.reference import compute_reference_outputs
from explorer_models_local import bge_m3
from explorer_models_local.reference import FOLDER, StoredReference, write_reference


def refresh(folder: Path = FOLDER) -> Path:
    """Store new reference outputs of BGE-M3 and return the path of the file."""
    outputs = compute_reference_outputs(bge_m3.BgeM3Encoder(bge_m3.load_model("cpu")))
    reference = StoredReference(
        model=bge_m3.MODEL, revision=bge_m3.REVISION, outputs=outputs.outputs
    )
    return write_reference(bge_m3.NAME, reference, folder)


if __name__ == "__main__":
    sys.stderr.write(f"wrote {refresh()}\n")
