"""The corpus of evaluation version v3 and the theses of it whose text holds a term.

The corpus is what the index of the whole university holds: every thesis of the catalog of
config/deployment/full.toml that DSpace publishes with a text file and whose text `extract`
has stored, one record per group of build_v3_targets.py. The record that stands for a group
is in the corpus, its other members are not.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from build_v3_targets import GROUPS_DETAILS_PATH
from catalog_v3 import is_public, iter_catalog, text_path
from generate_v2_queries import _start_worker, _terms_in_file

from explorer.deployment import Deployment


def read_standing() -> dict[str, str]:
    """The record that stands for each member of a group, as build_v3_targets.py chose it."""
    groups = json.loads(GROUPS_DETAILS_PATH.read_text(encoding="utf-8"))
    return {
        item["handle"]: group["representative"] for group in groups for item in group["members"]
    }


def find_corpus(deployment: Deployment, standing: dict[str, str]) -> tuple[dict[str, Path], int]:
    """The stored text of each thesis of the corpus by its handle, and how many public theses
    that stand for themselves or their group have no stored text."""
    texts: dict[str, Path] = {}
    missing = 0
    for entry in iter_catalog(deployment):
        handle = entry["handle"]
        if not is_public(entry) or standing.get(handle, handle) != handle:
            continue
        path = text_path(deployment, entry)
        if path.is_file():
            texts[handle] = path
        else:
            missing += 1
    return texts, missing


def find_holders(terms: set[str], texts: dict[str, Path]) -> dict[str, set[str]]:
    """The theses whose text holds each term, compared as a student types it.

    The terms must already be in that form (`generate_v2_queries.squeezed`). The texts are
    read in parallel processes, one per core, and take tens of minutes for the whole corpus.
    """
    handles = sorted(texts)
    found: dict[str, set[str]] = {term: set() for term in terms}
    with ProcessPoolExecutor(initializer=_start_worker, initargs=(terms,)) as pool:
        held = pool.map(_terms_in_file, [texts[handle] for handle in handles], chunksize=200)
        for handle, hits in zip(handles, held, strict=True):
            for term in hits:
                found[term].add(handle)
    print(f"{len(terms)} terms looked up in {len(handles)} texts of the corpus")
    return found
