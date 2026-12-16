"""Explain a few edges of the neighbor graph from their chunk pairs, and check every claim.

A static page cannot call the LLM, so the explanations are made in advance for the edges
of a few sample theses: one random thesis from each of the six largest faculties, with its
five nearest neighbors by `chunk-mean`, 30 edges. The LLM sees only the chunk pairs of an
edge and never the titles, so every claim can be checked against them.

The chunk pairs of an edge come as in chunk_pairs.py: each chunk of A gets the similarity
of its best match in B minus its mean over the 100 nearest theses of A, so a title page
that fits every thesis falls back. The best chunks of A then bring their best chunk of B.
Each chunk of B is used once, and the declarations and acknowledgements that
chunk_pairs.py marked are left out.

gpt-oss-120b names up to four aspects that both theses share (topic, method, data,
domain), each with the pairs it rests on. Then it checks every aspect against the cited
passages, for A and B separately, and an aspect holds only when both sides support it.

Theses named with --theses get their five edges explained the same way, for a reader who
wants an example from a field they know. Their chunk pairs go to a file of their own, so
the random sample keeps its pairs and its saved answers. In explanations.json their edges
come first, which makes the neighborhood page open on the first of them, and they get a
summary of their own.

Run from the repository root after chunk_pairs.py, with the password of the dev database
in EXPLORER_DATABASE_PASSWORD and EINFRA_API_KEY in .env:

    uv run python experiments/06-maps/explain_edges.py [--theses 20.500.11956/192893 ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from chunk_pairs import CANDIDATES, CHUNKS_FILE, ChunkVectors, best_matches, load_chunk_vectors
from common import (
    THESES_FILE,
    WORK_DIR,
    Neighbors,
    Thesis,
    connect_dev,
    find_nearest,
    graph_file,
    join_current_public,
    load_graph,
    load_vectors,
    read_theses,
    vectors_file,
)
from llm import MODEL, Answer, ask_all

REPRESENTATION = "chunk-mean"
SEED = 6
SAMPLE_FACULTIES = 6
EDGES_PER_SAMPLE = 5
PAIRS = 5
# A sample thesis needs enough chunks to give its pairs a choice.
MIN_CHUNKS = 20
KINDS = ("téma", "metoda", "data", "oblast")
SETTINGS = f"{REPRESENTATION} {SEED} {SAMPLE_FACULTIES} {EDGES_PER_SAMPLE} {PAIRS} {MIN_CHUNKS}"

PAIRS_FILE = WORK_DIR / "edge-pairs.json"
CHOSEN_PAIRS_FILE = WORK_DIR / "edge-pairs-chosen.json"
EXPLANATIONS_FILE = WORK_DIR / "explanations.json"
EXPLAIN_DIR = WORK_DIR / "llm" / "explanations"
CHECK_DIR = WORK_DIR / "llm" / "checks"

_TEXTS_SQL = f"""
SELECT k.id, k.position, k.text FROM chunks_sentences_1000.chunks k {join_current_public("k")}
WHERE k.id = ANY(%s)
"""

EXPLAIN_SYSTEM = (
    "Porovnáváš dvě závěrečné práce Univerzity Karlovy. Dostaneš dvojice podobných pasáží:"
    " pasáž A je vždy z první práce, pasáž B z druhé. Vycházej jen z těchto pasáží a nic"
    " nedomýšlej. Odpovídej česky a jen JSON."
)
CHECK_SYSTEM = (
    "Kontroluješ tvrzení o dvou závěrečných pracích proti jejich pasážím. Pro každou práci"
    " zvlášť rozhodni, jestli její pasáže tvrzení podporují: tvrzení v nich přímo stojí,"
    " nebo z nich jasně plyne. Obecné znalosti se nepočítají. Odpovídej česky a jen JSON."
)


def choose_samples(theses: list[Thesis], chunks: ChunkVectors) -> list[int]:
    """Return one random thesis with at least `MIN_CHUNKS` chunks from each largest faculty."""
    rng = np.random.default_rng(SEED)
    sizes = np.diff(chunks.starts)
    faculties = Counter(thesis.faculty for thesis in theses if thesis.faculty)
    samples = []
    for faculty, _ in faculties.most_common(SAMPLE_FACULTIES):
        rows = [
            row
            for row, thesis in enumerate(theses)
            if thesis.faculty == faculty and sizes[row] >= MIN_CHUNKS
        ]
        samples.append(int(rng.choice(rows)))
    return samples


def select_pairs(
    chunks: ChunkVectors, a: int, b: int, candidates: Neighbors
) -> list[tuple[int, int, float]]:
    """Return up to `PAIRS` chunk pairs of the edge a-b as rows of `chunks`, with their cosine."""
    others = candidates if b in candidates else np.append(candidates, b)
    sizes = np.array([len(chunks.of(other)) for other in others])
    segment_starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    own = chunks.of(a)
    stacked = np.concatenate([chunks.of(other) for other in others])
    matches = best_matches(own, stacked, segment_starts)
    column = int(np.flatnonzero(others == b)[0])
    lift = matches[:, column] - matches.mean(axis=1)
    a_start, b_start = int(chunks.starts[a]), int(chunks.starts[b])
    theirs = chunks.of(b)
    excluded = chunks.is_template[b_start : chunks.starts[b + 1]].copy()
    pairs: list[tuple[int, int, float]] = []
    for row in np.argsort(-lift):
        if chunks.is_template[a_start + row]:
            continue
        similarities = np.where(excluded, -np.inf, theirs @ own[row])
        best = int(np.argmax(similarities))
        if not np.isfinite(similarities[best]):
            break
        excluded[best] = True
        pairs.append((a_start + int(row), b_start + best, float(similarities[best])))
        if len(pairs) == PAIRS:
            break
    return pairs


def read_chunk_texts(connection: Any, chunk_ids: list[int]) -> dict[int, tuple[int, str]]:
    """Return the position and text of each chunk, all of them from public theses."""
    rows = connection.execute(_TEXTS_SQL, (chunk_ids,)).fetchall()
    texts = {chunk_id: (position, text) for chunk_id, position, text in rows}
    if missing := set(chunk_ids) - texts.keys():
        raise SystemExit(f"{len(missing)} chunks have no public text, build the chunk pairs again")
    return texts


def pair_edges(
    ids: list[str], chunks: ChunkVectors, chosen: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Return the edges `chosen` with the texts of their chunk pairs, read from the database.

    Each edge names its ends by rows of `ids` as "a" and "b" and may carry more fields. The
    result names them by thesis id.
    """
    candidates, _ = find_nearest(load_vectors("chunk-mean", ids), CANDIDATES)
    rows = [select_pairs(chunks, edge["a"], edge["b"], candidates[edge["a"]]) for edge in chosen]
    chunk_ids = sorted(
        {int(chunks.chunk_ids[row]) for edge_rows in rows for pair in edge_rows for row in pair[:2]}
    )
    texts = read_chunk_texts(connect_dev(), chunk_ids)
    sizes = np.diff(chunks.starts)
    result = []
    for edge, edge_rows in zip(chosen, rows, strict=True):
        pairs = []
        for a_row, b_row, cosine in edge_rows:
            a_position, a_text = texts[int(chunks.chunk_ids[a_row])]
            b_position, b_text = texts[int(chunks.chunk_ids[b_row])]
            pairs.append(
                {
                    "similarity": round(cosine, 4),
                    "a_position": a_position,
                    "a_text": a_text,
                    "b_position": b_position,
                    "b_text": b_text,
                }
            )
        a, b = edge["a"], edge["b"]
        result.append(
            {
                **edge,
                "a": ids[a],
                "b": ids[b],
                "a_chunks": int(sizes[a]),
                "b_chunks": int(sizes[b]),
                "pairs": pairs,
            }
        )
    return result


def build_edge_pairs(theses: list[Thesis], samples: list[int] | None) -> list[dict[str, Any]]:
    """Return the edges of the sample theses with the texts of their chunk pairs.

    `samples` are rows of `theses`, None for the random sample of `choose_samples`.
    """
    ids = [thesis.thesis_id for thesis in theses]
    chunks = load_chunk_vectors(ids, mapped=True)
    sizes = np.diff(chunks.starts)
    if samples is None:
        samples = choose_samples(theses, chunks)
    elif short := [ids[row] for row in samples if sizes[row] < MIN_CHUNKS]:
        raise SystemExit(f"fewer than {MIN_CHUNKS} chunks: {', '.join(short)}")
    neighbors, similarities = load_graph(REPRESENTATION, ids)
    chosen = [
        {
            "a": a,
            "b": int(neighbors[a, rank]),
            "rank": rank + 1,
            "similarity": round(float(similarities[a, rank]), 4),
        }
        for a in samples
        for rank in range(EDGES_PER_SAMPLE)
    ]
    return pair_edges(ids, chunks, chosen)


def load_or_build(
    path: Path, key: Any, build: Callable[[], list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    """Return the edges with chunk pairs that `path` holds under `key`, or build and store them.

    They are built again when `key` changed or when a file they come from is newer: the
    theses, the vectors and the graph of the representation, or the chunk vectors.
    """
    sources = (THESES_FILE, vectors_file("chunk-mean"), graph_file(REPRESENTATION), CHUNKS_FILE)
    if path.exists() and all(path.stat().st_mtime > source.stat().st_mtime for source in sources):
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored.get("settings") == key:
            return stored["edges"]
    edges = build()
    stored = {"settings": key, "edges": edges}
    path.write_text(json.dumps(stored, ensure_ascii=False, indent=1), encoding="utf-8")
    return edges


def explain_prompt(pairs: list[dict[str, Any]]) -> str:
    blocks = [
        f"Dvojice {number}\nA: {pair['a_text']}\nB: {pair['b_text']}"
        for number, pair in enumerate(pairs, 1)
    ]
    return (
        "\n\n".join(blocks)
        + "\n\nNajdi dva až čtyři konkrétní aspekty, které mají obě práce podle pasáží"
        " společné: téma, metodu, data nebo oblast. Každý aspekt popiš jednou větou o obou"
        " pracích, nejvýš 30 slov, například „Obě práce měří … pomocí …“. Jmenuj pojmy,"
        " metody a data z pasáží. U každého aspektu uveď čísla dvojic, ze kterých vychází."
        " Když pasáže sdílejí jen formální text (prohlášení, obsah, citace bez společného"
        " tématu), vrať prázdný seznam.\n\n"
        'Odpověz jen JSON: {"aspects": [{"kind": "téma|metoda|data|oblast", "claim": "…",'
        ' "pairs": [1, 2]}]}'
    )


def check_prompt(claim: str, cited: list[tuple[int, dict[str, Any]]]) -> str:
    side_a = "\n\n".join(f"[{number}] {pair['a_text']}" for number, pair in cited)
    side_b = "\n\n".join(f"[{number}] {pair['b_text']}" for number, pair in cited)
    return (
        f"Tvrzení: {claim}\n\nPasáže z práce A:\n{side_a}\n\nPasáže z práce B:\n{side_b}\n\n"
        "Podporují pasáže práce A tvrzení? Podporují ho pasáže práce B?\n\n"
        'Odpověz jen JSON: {"a": true nebo false, "b": true nebo false,'
        ' "reason": "jedna krátká věta"}'
    )


def is_pair_number(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= PAIRS


def is_explanation(parsed: Answer) -> bool:
    aspects = parsed.get("aspects")
    return (
        isinstance(aspects, list)
        and len(aspects) <= 4
        and all(
            isinstance(aspect, dict)
            and str(aspect.get("kind", "")).strip().lower() in KINDS
            and isinstance(aspect.get("claim"), str)
            and 0 < len(aspect["claim"]) <= 400
            and isinstance(aspect.get("pairs"), list)
            and len(aspect["pairs"]) > 0
            and all(is_pair_number(number) for number in aspect["pairs"])
            for aspect in aspects
        )
    )


def is_check(parsed: Answer) -> bool:
    return (
        isinstance(parsed.get("a"), bool)
        and isinstance(parsed.get("b"), bool)
        and isinstance(parsed.get("reason"), str)
    )


def explain(edges: list[dict[str, Any]]) -> None:
    """Add to each edge its aspects, each with the result of its check."""
    answers = ask_all(
        EXPLAIN_DIR,
        EXPLAIN_SYSTEM,
        [(explain_prompt(edge["pairs"]), {"a": edge["a"], "b": edge["b"]}) for edge in edges],
        is_explanation,
    )
    checks: list[tuple[str, dict[str, Any]]] = []
    for edge, answer in zip(edges, answers, strict=True):
        edge["aspects"] = []
        for aspect in answer["aspects"]:
            # A number above the pairs of this edge cites nothing, so such an aspect cannot hold.
            cited = [n for n in dict.fromkeys(aspect["pairs"]) if n <= len(edge["pairs"])]
            item = {
                "kind": aspect["kind"].strip().lower(),
                "claim": aspect["claim"],
                "pairs": cited,
            }
            edge["aspects"].append(item)
            if cited:
                prompt = check_prompt(item["claim"], [(n, edge["pairs"][n - 1]) for n in cited])
                checks.append((prompt, {"a": edge["a"], "b": edge["b"]}))
            else:
                item.update(a=False, b=False, reason="cituje dvojici, která neexistuje")
    verdicts = iter(ask_all(CHECK_DIR, CHECK_SYSTEM, checks, is_check))
    for edge in edges:
        for item in edge["aspects"]:
            if item["pairs"]:
                verdict = next(verdicts)
                item.update(a=verdict["a"], b=verdict["b"], reason=verdict["reason"])
            item["holds"] = item["a"] and item["b"]


def summarize(edges: list[dict[str, Any]]) -> dict[str, Any]:
    aspects = [item for edge in edges for item in edge["aspects"]]
    return {
        "edges": len(edges),
        "aspects": len(aspects),
        "aspects_holding": sum(item["holds"] for item in aspects),
        "only_a": sum(item["a"] and not item["b"] for item in aspects),
        "only_b": sum(item["b"] and not item["a"] for item in aspects),
        "edges_without_aspects": sum(not edge["aspects"] for edge in edges),
        "edges_without_holding_aspect": sum(
            not any(item["holds"] for item in edge["aspects"]) for edge in edges
        ),
        "kinds": dict(Counter(item["kind"] for item in aspects)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--theses",
        nargs="+",
        default=[],
        metavar="ID",
        help="explain the edges of these theses too, such as 20.500.11956/192893",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    # A thesis named twice would get its edges twice and count twice in the summary.
    named = list(dict.fromkeys(args.theses))
    theses = read_theses()
    row_of = {thesis.thesis_id: row for row, thesis in enumerate(theses)}
    if unknown := [thesis_id for thesis_id in named if thesis_id not in row_of]:
        raise SystemExit(f"not on the map: {', '.join(unknown)}")
    sample = load_or_build(PAIRS_FILE, SETTINGS, lambda: build_edge_pairs(theses, None))
    chosen: list[dict[str, Any]] = []
    if named:
        rows = [row_of[thesis_id] for thesis_id in named]
        chosen_key = [SETTINGS, *named]
        chosen = load_or_build(
            CHOSEN_PAIRS_FILE, chosen_key, lambda: build_edge_pairs(theses, rows)
        )
    edges = chosen + sample
    explain(edges)
    summary = summarize(sample)
    output: dict[str, Any] = {"model": MODEL, "representation": REPRESENTATION, "summary": summary}
    if chosen:
        output["chosen"] = {"theses": named, "summary": summarize(chosen)}
    output["edges"] = edges
    EXPLANATIONS_FILE.write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({key: value for key, value in output.items() if key != "edges"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
