"""Download the models that the reference outputs name: `python -m explorer_models_local.download`.

CI runs it before the tests marked model, so the time limit of a test does not include
a download. A model that is in the cache of Hugging Face already only loads.
"""

import sys

from explorer_models_local.reference import read_reference, stored_names


def main() -> None:
    """Download every model and revision that has reference outputs."""
    from sentence_transformers import SentenceTransformer

    for name in stored_names():
        reference = read_reference(name)
        sys.stderr.write(f"{name}: {reference.model} at {reference.revision}\n")
        # Loading fetches exactly the files that a load needs, not the whole repository.
        SentenceTransformer(reference.model, device="cpu", revision=reference.revision)


if __name__ == "__main__":
    main()
