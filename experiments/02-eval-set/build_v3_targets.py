"""Targets of the known-item queries of evaluation version v3, and the groups of records.

v3 keeps the 400 targets of v2, numbers 1 to 200 in dev and 201 to 400 in test, and adds
200 new targets to test, numbers 401 to 600. The targets of v2 over-represent English,
Slovak and doctoral theses, so the new ones are drawn in the shares of the whole university:
the candidates are sorted by language, faculty, type and decade, in random order within the
last of them, and every k-th one is taken from a random start. Each of the four then keeps
its share among the candidates on average, and the first keys come closest.

A candidate is a thesis that DSpace publishes, whose defence status is O or missing as in
v1, with a text file of 20,000 bytes or more, a translated title and an abstract in the
metadata, and that stands for its group if it has one. The targets of v2 and the other
records of their groups are left out.

A new draw would replace the targets on which queries may already rest, so the script stops
when data/eval-v3/targets.json exists. A target of v2 that DSpace no longer publishes with
a text file is left out, since the corpus holds only what the index holds.

The groups are those of groups.py over the whole catalog. Over the whole university the last
defended public record stands for its group, or a failed attempt when no defended record is
public, so a target of v2 that does not stand for its group is replaced by the record that
does. Its queries are checked against the text of that record later, when
the queries are written.

Outputs: eval/v3/groups.txt (a member and its representative per line, handles only),
data/eval-v3/groups.json (the groups with titles and authors, for inspection) and
data/eval-v3/targets.json. Reads the catalog of config/deployment/full.toml.

Usage:
    EVAL_VERSION=v3 python experiments/02-eval-set/build_v3_targets.py
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

from catalog_v3 import is_public, iter_catalog, load_full_deployment
from common import DATA_DIR, EVAL_DIR, REPO_ROOT, require_version, shown, utf8_stdout
from groups import Member, candidate_groups, member, representative, same_work, shape

V2_PARTS = ("dev", "test")
NEW_TARGETS = 200
FIRST_NEW_NUMBER = 401
MIN_TEXT_BYTES = 20_000
SEED = 20261213
TARGET_NUMBER = re.compile(r"ki-(\d+)-")
GROUPS_PATH = EVAL_DIR / "groups.txt"
GROUPS_DETAILS_PATH = DATA_DIR / "groups.json"
TARGETS_PATH = DATA_DIR / "targets.json"


@dataclass
class Candidate:
    """A thesis that can become a new target, with the keys it is sorted by."""

    handle: str
    language: str
    faculty: str
    thesis_type: str
    decade: str

    def key(self) -> tuple[str, str, str, str]:
        return (self.language, self.faculty, self.thesis_type, self.decade)


@dataclass
class Target:
    """A target of v3. `v2_handle` is the target of v2 it replaces, None for a new one."""

    part: str
    number: int
    handle: str
    v2_handle: str | None


def read_targets() -> list[Target]:
    """The targets of v3 as this script wrote them into data/eval-v3/targets.json."""
    return [Target(**item) for item in json.loads(TARGETS_PATH.read_text(encoding="utf-8"))]


def read_v2_targets() -> list[Target]:
    """The targets of v2 with the numbers of their query groups, in the order of the numbers."""
    found: dict[int, Target] = {}
    for part in V2_PARTS:
        path = REPO_ROOT / "eval" / "v2" / part / "queries.jsonl"
        with path.open(encoding="utf-8") as file:
            for line in file:
                query = json.loads(line)
                match = TARGET_NUMBER.match(query["group"])
                if query["target"] and match:
                    number = int(match[1])
                    found[number] = Target(part, number, query["target"], query["target"])
    return [found[number] for number in sorted(found)]


def decade(year: str | None) -> str:
    """The decade of a year such as "2015" or "2015-06-20", "" without a year."""
    return f"{year[:3]}0s" if year and year[:4].isdigit() else ""


def is_candidate(entry: dict[str, Any]) -> bool:
    body = entry["body"]
    return (
        is_public(entry)
        and body["size"] >= MIN_TEXT_BYTES
        and entry["defence_status"] in (None, "O")
        and bool(entry["title_translated"])
        and bool(entry["abstract_cs"] or entry["abstract_en"])
    )


def to_candidate(entry: dict[str, Any]) -> Candidate:
    return Candidate(
        handle=entry["handle"],
        language=entry["language"] or "",
        faculty=entry["faculty"] or "",
        thesis_type=(entry["thesis_type"] or "").casefold(),
        decade=decade(entry["year"]),
    )


def draw_systematic(candidates: list[Candidate], total: int, rng: random.Random) -> list[Candidate]:
    """Every k-th candidate from a random start, in the order of the keys and in random order
    within them, so that each key keeps its share among the candidates on average."""
    if len(candidates) < total:
        raise SystemExit(f"{len(candidates)} candidates, fewer than {total} targets")
    shuffled = list(candidates)
    rng.shuffle(shuffled)
    ordered = sorted(shuffled, key=Candidate.key)
    step = len(ordered) / total
    start = rng.random() * step
    return [ordered[int(start + index * step)] for index in range(total)]


def find_groups(members: list[Member]) -> dict[tuple[str, str], list[Member]]:
    return {found: items for found, items in candidate_groups(members).items() if same_work(items)}


def choose_representatives(
    groups: dict[tuple[str, str], list[Member]], public: set[str]
) -> dict[tuple[str, str], Member]:
    """The record that stands for each group with a public record: the last defended one, or
    a failed attempt when no defended record is public."""
    return {
        found: best
        for found, items in groups.items()
        if (best := representative(items, set(), public)) is not None
    }


def write_groups(
    groups: dict[tuple[str, str], list[Member]], chosen: dict[tuple[str, str], Member]
) -> None:
    lines = sorted(
        (item.handle, best.handle) for found, best in chosen.items() for item in groups[found]
    )
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    GROUPS_PATH.write_text(
        "".join(f"{handle} {best}\n" for handle, best in lines), encoding="utf-8", newline="\n"
    )
    details = [
        {
            "key": " | ".join(found),
            "shape": shape(groups[found]),
            "representative": best.handle,
            "members": [asdict(item) for item in groups[found]],
        }
        for found, best in sorted(chosen.items(), key=lambda pair: pair[1].handle)
    ]
    GROUPS_DETAILS_PATH.write_text(
        json.dumps(details, ensure_ascii=False, indent=1), encoding="utf-8"
    )


def replace_by_representatives(targets: list[Target], standing: dict[str, str]) -> list[Target]:
    """The targets of v2, each replaced by the record that stands for its group in v3."""
    return [
        Target(item.part, item.number, standing.get(item.handle, item.handle), item.v2_handle)
        for item in targets
    ]


def print_shares(label: str, chosen: Iterable[Candidate], pool: list[Candidate]) -> None:
    """The share of each value of a key among the targets against the candidates."""
    picked = list(chosen)
    for name in ("language", "thesis_type", "decade", "faculty"):
        among_pool = Counter(getattr(item, name) for item in pool)
        among_picked = Counter(getattr(item, name) for item in picked)
        shares = [
            f"{value or '?'} {among_picked[value]} ({100 * count / len(pool):.1f} %)"
            for value, count in among_pool.most_common(8)
        ]
        print(f"{label} by {name}, targets (share of candidates): {', '.join(shares)}")


def main() -> None:
    utf8_stdout()
    require_version("v3")
    if TARGETS_PATH.exists():
        raise SystemExit(f"{shown(TARGETS_PATH)} exists, queries may rest on it")
    deployment = load_full_deployment()
    members: list[Member] = []
    public: set[str] = set()
    pool: dict[str, Candidate] = {}
    for entry in iter_catalog(deployment):
        members.append(member(entry))
        if is_public(entry):
            public.add(entry["handle"])
        if is_candidate(entry):
            pool[entry["handle"]] = to_candidate(entry)
    print(f"{len(members)} theses in the catalog, {len(public)} public with a text file")

    groups = find_groups(members)
    chosen = choose_representatives(groups, public)
    write_groups(groups, chosen)
    group_of = {item.handle: found for found, items in groups.items() for item in items}
    standing = {
        item.handle: chosen[found].handle
        for found, items in groups.items()
        if found in chosen
        for item in items
    }
    print(f"{len(groups)} groups, {len(chosen)} with a public record: {shown(GROUPS_PATH)}")

    v2_targets = read_v2_targets()
    standing_targets = replace_by_representatives(v2_targets, standing)
    kept = [item for item in standing_targets if item.handle in public]
    replaced = sum(item.handle != item.v2_handle for item in kept)
    print(f"{len(kept)} targets of v2, {replaced} replaced by their representative")
    missing = [item.number for item in standing_targets if item.handle not in public]
    if missing:
        print(f"left out, not public with a text file: targets of v2 numbered {missing}")

    left_out = {item.v2_handle for item in v2_targets if item.v2_handle}
    for handle in list(left_out):
        if handle in group_of:
            left_out |= {item.handle for item in groups[group_of[handle]]}
    # A record that does not stand for its group is not in the corpus.
    candidates = sorted(
        (
            item
            for handle, item in pool.items()
            if handle not in left_out and standing.get(handle, handle) == handle
        ),
        key=lambda item: item.handle,
    )
    drawn = draw_systematic(candidates, NEW_TARGETS, random.Random(SEED))
    print(f"{len(candidates)} candidates, {len(drawn)} new targets")
    print_shares("new targets", drawn, candidates)

    new = [
        Target("test", FIRST_NEW_NUMBER + index, item.handle, None)
        for index, item in enumerate(drawn)
    ]
    TARGETS_PATH.write_text(
        json.dumps([asdict(item) for item in kept + new], indent=1), encoding="utf-8"
    )
    print(f"targets: {shown(TARGETS_PATH)}")


if __name__ == "__main__":
    main()
