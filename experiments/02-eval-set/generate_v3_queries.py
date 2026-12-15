"""Known-item queries of evaluation version v3: those of the 400 targets of v2, and those that
the LLM writes for the 200 new targets.

build_v3_targets.py drew the targets into data/eval-v3/targets.json. Each new target of test
gets the query types of v2 test from the same prompts: title queries from the metadata,
about-short, about-sentence and detail in Czech and English, and the candidate exact terms.
The LLM (gpt-oss-120b on e-INFRA CZ) writes the queries, and every answer is kept with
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

Once every new target has its text, the script checks the queries against the corpus of v3
(corpus_v3.py) and writes them. A new target gets the first candidate term that no other text
of the corpus holds, under the other rules of v2. The targets of v2 keep their queries, with
title queries made from the titles in the catalog of v3. An exact query stays only if no
other text of the corpus holds its term, since a second thesis with the term would be
a second right answer. A target that build_v3_targets.py
replaced by the record that stands for its group keeps a detail query only if the text of
that record holds its passage.

A check run with --limit N asks only for the first N new targets with a text, prints their
queries and writes nothing into eval/. Outputs: data/eval-v3/llm/, data/eval-v3/texts/,
data/eval-v3/new-targets.jsonl (the records of the new targets with a text),
data/eval-v3/exact.json (why each candidate term of a new target was chosen or left out, and
which queries of a target of v2 were left out and why),
eval/v3/dev|test/queries.jsonl and qrels.txt, whose topics stay as topics.py added them,
eval/v3/dev|test/corpus.txt with the corpus the queries were checked against, and
eval/v3/groups.txt.

Usage:
    EVAL_VERSION=v3 python experiments/02-eval-set/generate_v3_queries.py --limit 3
    EVAL_VERSION=v3 python experiments/02-eval-set/generate_v3_queries.py
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from abstracts import abstracts_of
from build_v1_corpus import to_thesis
from build_v2_corpus import read_jsonl, with_abstracts, write_text
from build_v3_targets import TARGET_NUMBER, Target, read_targets
from catalog_v3 import is_public, iter_catalog, load_full_deployment, read_text
from common import (
    DATA_DIR,
    DATA_ROOT,
    EVAL_DIR,
    REPO_ROOT,
    TEXTS_DIR,
    Thesis,
    require_version,
    shown,
    utf8_stdout,
    write_theses,
)
from corpus_v3 import find_corpus, find_holders, read_standing, write_corpus
from generate_queries import (
    API_BASE,
    LLM_DIR,
    WORKERS,
    about_prompt,
    load_api_key,
    text_of,
    title_queries,
)
from generate_v2_queries import (
    choose_exact,
    exact_queries,
    print_check,
    private_names,
    same_prompt,
    squeezed,
    work,
)

from explorer.deployment import Deployment

RECORDS_PATH = DATA_DIR / "new-targets.jsonl"
EXACT_PATH = DATA_DIR / "exact.json"
SOURCE = "v3"
PARTS = ("dev", "test")
# The new targets join the test part, as the 200 targets of v2 test did.
PART = "test"
V2_EVAL_DIR = REPO_ROOT / "eval" / "v2"
V2_EXACT_PATH = DATA_ROOT / "eval-v2" / "exact.json"
# The targets of v2 dev are those of v1 with their answers, v2 test asked for its own.
V2_DETAIL_DIRS = {"dev": DATA_ROOT / "eval-v1" / "llm", "test": DATA_ROOT / "eval-v2" / "llm"}
NumberedThesis = tuple[int, Thesis]


@dataclass
class NewTargets:
    """The new targets by what a run can do with them, `waiting` and `lost` by their
    numbers."""

    ready: list[NumberedThesis] = field(default_factory=list)
    waiting: list[int] = field(default_factory=list)
    lost: list[int] = field(default_factory=list)
    # The words of the names of the people of each ready target. An exact term with any of
    # them is left out.
    names: dict[int, set[str]] = field(default_factory=dict)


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
        found.names[number] = private_names(entry)
    found.lost += numbers.values()
    found.ready.sort(key=lambda pair: pair[0])
    found.waiting.sort()
    found.lost.sort()
    return found


def kept_answer_fits(kind: str, record: dict[str, Any], thesis: Thesis, text: str) -> bool:
    """Whether a kept about or detail answer belongs to the target as it is now: an about
    answer to the prompt its metadata give, a detail answer to a passage its text holds."""
    if kind == "about":
        return same_prompt(record.get("prompt"), about_prompt(thesis))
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


def read_v2_queries() -> dict[int, list[dict[str, Any]]]:
    """The known-item queries of v2 by the number of their target."""
    found: dict[int, list[dict[str, Any]]] = {}
    for part in PARTS:
        for item in read_jsonl(V2_EVAL_DIR / part / "queries.jsonl"):
            match = TARGET_NUMBER.match(item["group"])
            if item["target"] and match:
                found.setdefault(int(match[1]), []).append(item)
    return found


def read_v2_terms() -> dict[int, str]:
    """The exact term that v2 chose for each target that has one, as a student types it."""
    logs = json.loads(V2_EXACT_PATH.read_text(encoding="utf-8"))
    return {
        log["number"]: squeezed(term["term"])
        for log in logs
        for term in log["terms"]
        if term["reason"] == "chosen"
    }


def read_v2_passage(target: Target) -> str:
    """The passage that the detail query of a target of v2 was written from, empty without
    one."""
    stem = (target.v2_handle or "").replace("/", "_")
    path = V2_DETAIL_DIRS[target.part] / f"{stem}.detail.json"
    if not path.exists():
        return ""
    return json.loads(path.read_text(encoding="utf-8")).get("passage") or ""


def carry_over(
    target: Target,
    queries: list[dict[str, Any]],
    thesis: Thesis,
    term_holders: set[str],
    passage_held: bool,
) -> tuple[list[dict[str, Any]], list[str]]:
    """The queries of a target of v2 that hold in v3, and why the others were left out.

    `thesis` is the target as the catalog of v3 has it, and the title queries are made again
    from its titles, so they follow the catalog: a replaced target gets the titles of its
    representative, and a title of v2 loses the HTML entities that the catalog no longer
    stores. An exact query stays only
    when its term stands in the text of the target and in no other text of the corpus.
    A target replaced by the record that stands for its group keeps its detail queries only
    when the text of that record holds their passage, and its queries point at that record.
    """
    replaced = target.handle != target.v2_handle
    kept = title_queries(target.number, thesis)
    reasons: list[str] = []
    for item in queries:
        if item["type"] == "title":
            continue
        if item["type"] == "exact" and term_holders != {target.handle}:
            others = len(term_holders - {target.handle})
            held = target.handle in term_holders
            reasons.append(
                f"{item['id']}: the term is in {others} other theses of the corpus"
                if held
                else f"{item['id']}: the term is not in the text of the target, {others} other "
                "theses hold it"
            )
            continue
        if item["type"] == "detail" and replaced and not passage_held:
            reasons.append(f"{item['id']}: the passage is not in the text of the representative")
            continue
        kept.append(
            {**item, "target": thesis.handle, "target_lang": thesis.language} if replaced else item
        )
    return kept, reasons


def write_part(part: str, queries: list[dict[str, Any]]) -> None:
    """Write the known-item queries of a part and their qrels, keeping the topics that
    topics.py added with their judgments."""
    folder = EVAL_DIR / part
    topics = [item for item in read_jsonl(folder / "queries.jsonl") if item["target"] is None]
    topic_ids = {item["id"] for item in topics}
    qrels_path = folder / "qrels.txt"
    lines = qrels_path.read_text(encoding="utf-8").splitlines() if qrels_path.exists() else []
    qrels = [line for line in lines if line.strip() and line.split()[0] in topic_ids]
    qrels += [f"{item['id']} 0 {item['target']} 2" for item in queries]
    write_text(
        folder / "queries.jsonl",
        [json.dumps(item, ensure_ascii=False) for item in queries + topics],
    )
    write_text(qrels_path, qrels)
    print(f"{part}: {len(queries)} known-item queries, {len(topics)} topics")


def write_queries(deployment: Deployment, found: NewTargets, results: list[dict[str, Any]]) -> None:
    """Check the queries of the targets of v2 and the exact terms of the new targets against
    the corpus, and write the known-item queries of v3."""
    standing = read_standing()
    texts, missing = find_corpus(deployment, standing)
    print(f"corpus: {len(texts)} theses, {missing} public theses without a stored text")
    kept_targets = [item for item in read_targets() if item.v2_handle is not None]
    v2_queries, v2_terms = read_v2_queries(), read_v2_terms()
    candidates = {squeezed(term["term"]) for result in results for term in result["candidates"]}
    holders = find_holders(candidates | set(v2_terms.values()), texts)

    entries = {
        entry["handle"]: entry
        for entry in iter_catalog(deployment, [item.handle for item in kept_targets])
    }
    queries: dict[str, list[dict[str, Any]]] = {part: [] for part in PARTS}
    logs: list[dict[str, Any]] = []
    for target in kept_targets:
        if target.handle not in texts:
            print(f"target {target.number} left out: no stored text")
            continue
        passage = read_v2_passage(target)
        text = read_text(deployment, entries[target.handle]) or ""
        kept, reasons = carry_over(
            target,
            v2_queries[target.number],
            to_thesis(entries[target.handle], SOURCE),
            holders.get(v2_terms.get(target.number, ""), set()),
            bool(passage) and passage in " ".join(text.split()),
        )
        queries[target.part] += kept
        logs.append({**asdict(target), "left_out": reasons})
    for (number, thesis), result in zip(found.ready, results, strict=True):
        chosen, log = choose_exact(
            thesis, result["candidates"], holders, found.names[number], None, text_of(thesis)
        )
        exact = exact_queries(number, thesis, chosen) if chosen else []
        queries[PART] += result["base"] + exact
        logs.append({"part": PART, "number": number, "handle": thesis.handle, "terms": log})
    EXACT_PATH.write_text(json.dumps(logs, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"checks of every target: {shown(EXACT_PATH)}")
    for part in PARTS:
        write_part(part, queries[part])
    write_corpus(texts, standing, PARTS)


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
    if args.limit is not None:
        return
    if found.waiting:
        print("eval/v3 is written once every new target has its text")
        return
    write_queries(deployment, found, results)


if __name__ == "__main__":
    main()
