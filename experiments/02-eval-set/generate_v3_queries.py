"""Known-item queries that the LLM writes for the 200 new targets of evaluation version v3.

build_v3_targets.py drew the targets into data/eval-v3/targets.json. Each new target of test
gets the query types of v2 test from the same prompts: title queries from the metadata,
about-short, about-sentence and detail in Czech and English, and the candidate exact terms.
The terms are checked against every text of the corpus later, once `extract` has stored them
all. The LLM (gpt-oss-120b on e-INFRA CZ) writes the queries, and every answer is kept with
its prompt in data/eval-v3/llm/, so a second run asks only for what is missing. The functions
of v1 return a kept about or detail answer without comparing its prompt. So before they run,
the script moves aside an about answer to another prompt and a detail answer whose passage
the text no longer holds, and the LLM is asked again. An answer moved aside stays on disk.

The texts are those that `extract` stores for config/deployment/full.toml, and a target whose
text is not there yet waits for a later run. A target that left the catalog, or that DSpace
no longer publishes with a text file, is reported apart, because no run will give it a text.
The script copies the text of each new target into data/eval-v3/texts/, where the functions
of v1 and v2 read it. It cleans the abstracts of the metadata, completes a cut one from the
text and takes a missing one from it, as abstracts.py did for the corpus of v2, so the
prompts get what they got in v2.

A check run with --limit N asks only for the first N new targets with a text and prints their
queries. Outputs: data/eval-v3/llm/, data/eval-v3/texts/ and data/eval-v3/new-targets.jsonl
(the records of the new targets with a text).

Usage:
    EVAL_VERSION=v3 python experiments/02-eval-set/generate_v3_queries.py --limit 3
    EVAL_VERSION=v3 python experiments/02-eval-set/generate_v3_queries.py
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from abstracts import abstracts_of
from build_v1_corpus import to_thesis
from build_v2_corpus import with_abstracts
from build_v3_targets import Target, read_targets
from catalog_v3 import is_public, iter_catalog, load_full_deployment, read_text
from common import (
    DATA_DIR,
    TEXTS_DIR,
    Thesis,
    require_version,
    shown,
    utf8_stdout,
    write_theses,
)
from generate_queries import API_BASE, LLM_DIR, WORKERS, about_prompt, load_api_key, text_of
from generate_v2_queries import print_check, work

from explorer.deployment import Deployment

RECORDS_PATH = DATA_DIR / "new-targets.jsonl"
SOURCE = "v3"
# The new targets join the test part, as the 200 targets of v2 test did.
PART = "test"
NumberedThesis = tuple[int, Thesis]


@dataclass
class NewTargets:
    """The new targets by what a run can do with them, the last two by their numbers."""

    ready: list[NumberedThesis] = field(default_factory=list)
    waiting: list[int] = field(default_factory=list)
    lost: list[int] = field(default_factory=list)


def prepare(entry: dict[str, Any], text: str) -> Thesis:
    """Build the record of a new target with its abstracts cleaned and completed as in v2.

    The abstracts of the metadata stay, a cut one gets the rest of its paragraph from the text,
    and a missing one is taken from the text, as abstracts.py does.
    """
    thesis = to_thesis(entry, SOURCE)
    return with_abstracts(thesis, abstracts_of(thesis, text, Counter()))


def copy_text(thesis: Thesis, text: str) -> None:
    """Write the text where `text_of` of v1 and v2 reads it, replacing an earlier copy."""
    path = TEXTS_DIR / f"{thesis.stem}.txt"
    partial = path.with_name(path.name + ".part")
    partial.write_text(text, encoding="utf-8", newline="")
    partial.replace(path)


def load_new_targets(deployment: Deployment, targets: list[Target]) -> NewTargets:
    """Read the new targets from the catalog and copy the texts of those that have one.

    A target is ready when `extract` has stored its text, it waits while DSpace publishes it
    with a text file that is not stored yet, and it is lost when it left the catalog or DSpace
    no longer publishes it with a text file. Ready targets come in the order of their numbers.
    """
    numbers = {item.handle: item.number for item in targets if item.v2_handle is None}
    TEXTS_DIR.mkdir(parents=True, exist_ok=True)
    found = NewTargets()
    for entry in iter_catalog(deployment, list(numbers)):
        number = numbers.pop(entry["handle"])
        text = read_text(deployment, entry) if is_public(entry) else None
        if text is None:
            (found.waiting if is_public(entry) else found.lost).append(number)
            continue
        thesis = prepare(entry, text)
        copy_text(thesis, text)
        found.ready.append((number, thesis))
    found.lost += numbers.values()
    found.ready.sort(key=lambda pair: pair[0])
    found.waiting.sort()
    found.lost.sort()
    return found


def kept_answer_fits(kind: str, record: dict[str, Any], thesis: Thesis, text: str) -> bool:
    """Whether a kept about or detail answer belongs to the target as it is now: an about
    answer to the prompt its metadata give, a detail answer to a passage its text holds."""
    if kind == "about":
        return record.get("prompt") == about_prompt(thesis)
    passage = record.get("passage") or ""
    return bool(passage) and passage in " ".join(text.split())


def set_aside_stale(thesis: Thesis, text: str, folder: Path = LLM_DIR) -> list[Path]:
    """Rename the kept about and detail answers that no longer fit the target, so that the
    functions of v1 ask the LLM again, and return their new paths."""
    moved: list[Path] = []
    for kind in ("about", "detail"):
        path = folder / f"{thesis.stem}.{kind}.json"
        if not path.exists():
            continue
        if kept_answer_fits(kind, json.loads(path.read_text(encoding="utf-8")), thesis, text):
            continue
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
        moved.append(path.replace(path.with_name(f"{thesis.stem}.{kind}.stale-{stamp}.json")))
    return moved


def print_counts(results: list[dict[str, Any]]) -> None:
    """How many queries of each type the targets got, and how many targets got no term."""
    types = Counter(item["type"] for result in results for item in result["base"])
    without = sum(not result["candidates"] for result in results)
    print(", ".join(f"{kind} {count}" for kind, count in sorted(types.items())))
    print(f"{len(results) - without} targets with candidate exact terms, {without} without")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit", type=int, help="only the first N new targets with a text, printed"
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit takes a number of targets, 1 or more")
    utf8_stdout()
    require_version("v3")
    deployment = load_full_deployment()
    found = load_new_targets(deployment, read_targets())
    write_theses(RECORDS_PATH, [thesis for _, thesis in found.ready])
    print(f"{len(found.ready)} new targets with a text in {shown(RECORDS_PATH)}")
    print(f"{len(found.waiting)} wait for their text")
    if found.lost:
        print(f"lost, no longer public with a text file: new targets numbered {found.lost}")
    jobs = found.ready if args.limit is None else found.ready[: args.limit]

    from openai import OpenAI

    client = OpenAI(base_url=API_BASE, api_key=load_api_key(), timeout=180)
    LLM_DIR.mkdir(parents=True, exist_ok=True)
    for _, thesis in jobs:
        for path in set_aside_stale(thesis, text_of(thesis)):
            print(f"set aside, asked again: {shown(path)}")

    def run(job: NumberedThesis) -> dict[str, Any]:
        return work(client, PART, *job)

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        results = list(pool.map(run, jobs))
    if args.limit is not None:
        for (number, thesis), result in zip(jobs, results, strict=True):
            unchecked = [{**term, "reason": "checked later"} for term in result["candidates"]]
            print_check(PART, number, thesis, result, unchecked, [])
    print_counts(results)
    print(f"LLM answers: {shown(LLM_DIR)}")


if __name__ == "__main__":
    main()
