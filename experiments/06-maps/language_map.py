"""Test whether the map groups theses by their language, on map v1 and on pairs of abstracts.

BGE-M3 should place a text by its content, whatever its language. Two tests check that.

The first counts how many of the 10 nearest theses share the language of a thesis. Theses
in English gather in some fields, so even a model blind to language gives them more
English neighbors than the 10 % of English theses in v1. The count is compared with the
count expected if the languages were shuffled among the theses of each topic of map v1,
which keeps that gathering. The topics come from the same vectors, so if they split by
language, the comparison hides part of the effect.

The second test needs no such correction. Most theses have a Czech and an English abstract
of the same content. A sample of them is embedded in both languages, and each abstract
looks for its nearest abstracts in that pool. Every thesis is there in both languages, so
a model blind to language would find half of them in the other language.

The language of a thesis is the language of its title as DSpace records it. The figure
shows map v1 colored by that language next to a map of the pool, in which a line joins the
two abstracts of one thesis.

Run from the repository root after topic_map.py, with the password of the dev database in
EXPLORER_DATABASE_PASSWORD (the database is read only when the sample is not stored yet):

    uv run python experiments/06-maps/language_map.py
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from typing import Any

import numpy as np
import numpy.typing as npt
from common import WORK_DIR, Matrix, connect_dev, join_current_public, load_graph, read_theses

REPRESENTATIONS = ("chunk-mean", "title-abstract", "chunk-pairs")
K = 10
SEED = 6
# Theses per language of the thesis in the pairs of abstracts, about 12 minutes on the CPU.
SAMPLE = 250
BATCH = 32
PAIRS_FILE = WORK_DIR / "abstract-pairs.json"
PAIR_VECTORS_FILE = WORK_DIR / "abstract-pair-vectors.npz"
RESULT_FILE = WORK_DIR / "language-map.json"
FIGURE_FILE = WORK_DIR / "language-map.png"

NAMES = {"cs": "čeština", "en": "angličtina", "sk": "slovenština", "other": "jiný jazyk"}
COLORS = {"cs": "#b4b4b4", "en": "#257de0", "sk": "#f47230", "other": "#00b894"}

# Letters of Czech (and Slovak) that English text does not use.
_CZECH_LETTERS = re.compile(r"[ěščřžýáíéůúťďňĚŠČŘŽÝÁÍÉŮÚŤĎŇ]")
_ABSTRACTS_SQL = (
    f"SELECT v.thesis_id, v.metadata FROM catalog.versions v {join_current_public('v')}"
    " WHERE v.thesis_id = ANY(%s) ORDER BY v.thesis_id"
)

type Labels = npt.NDArray[np.str_]


def language_group(language: str | None) -> str:
    """Return the language as the figure groups it: Czech, English, Slovak or another one."""
    return language if language in ("cs", "en", "sk") else "other"


def expected_share(
    languages: Labels, nearest: npt.NDArray[np.int64], groups: Labels, language: str
) -> float:
    """Return the share of `language` among the neighbors expected if languages were shuffled.

    The languages are shuffled among the theses of each group, and each thesis in
    `language` keeps its own. A neighbor in another group is then in `language` with the
    share of the language in its group. A neighbor in the same group draws from the other
    theses of the group, which hold one thesis in `language` fewer.
    """
    rows = np.flatnonzero(languages == language)
    _, group_of, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    counts = np.bincount(group_of, weights=languages == language, minlength=len(sizes))
    neighbor_groups = group_of[nearest[rows]]
    same_group = neighbor_groups == group_of[rows][:, None]
    count, size = counts[neighbor_groups], sizes[neighbor_groups]
    shares = np.where(same_group, (count - 1) / np.maximum(size - 1, 1), count / size)
    return float(np.mean(shares))


def same_language_shares(
    languages: Labels, neighbors: npt.NDArray[np.int64], groups: dict[str, Labels]
) -> dict[str, dict[str, Any]]:
    """Return, per language, the share of neighbors in that language, seen and expected."""
    nearest = neighbors[:, :K]
    shares: dict[str, dict[str, Any]] = {}
    for language in ("cs", "en", "sk"):
        rows = np.flatnonzero(languages == language)
        result: dict[str, Any] = {
            "theses": len(rows),
            "seen": round(float(np.mean(languages[nearest[rows]] == language)), 3),
        }
        for name, labels in groups.items():
            expected = expected_share(languages, nearest, labels, language)
            result[f"expected_in_{name}"] = round(expected, 3)
        shares[language] = result
    return shares


def czech_letters(text: str) -> float:
    """Return the Czech letters per 100 characters of `text`."""
    return 100 * len(_CZECH_LETTERS.findall(text)) / max(len(text), 1)


def pair_problem(czech: str, english: str) -> str | None:
    """Return why the two abstracts are not a Czech and an English text, or None if they are.

    DSpace sometimes keeps one text under both languages, or a text under the tag of the
    other language. A Czech abstract has about 6 to 15 Czech letters per 100 characters. An
    English one mostly has fewer than 1, in names or in the Czech title at its start.
    """
    if czech.strip() == english.strip():
        return "same text"
    if czech_letters(czech) < 2:
        return "Czech abstract without Czech letters"
    if czech_letters(english) >= 2:
        return "English abstract with Czech letters"
    return None


def choose_pairs(connection: Any, languages: dict[str, str]) -> dict[str, Any]:
    """Return a sample of theses in Czech and in English, each with both abstracts.

    Only theses in Czech or English take part: the Czech abstract of a Slovak thesis is
    often Slovak.
    """
    candidates = sorted(i for i, language in languages.items() if language in ("cs", "en"))
    pairs: dict[str, dict[str, str]] = {}
    problems: Counter[str] = Counter()
    for thesis_id, metadata in connection.execute(_ABSTRACTS_SQL, [candidates]).fetchall():
        abstracts: dict[str, str] = {}
        # Each metadata entry is [field, value, language], the language as "cs_CZ" or null.
        for field, value, value_language in metadata:
            if field == "dc.description.abstract" and value_language:
                abstracts.setdefault(value_language[:2], value)
        if not (abstracts.get("cs") and abstracts.get("en")):
            continue
        problem = pair_problem(abstracts["cs"], abstracts["en"])
        if problem:
            problems[problem] += 1
        else:
            pairs[thesis_id] = {"cs": abstracts["cs"], "en": abstracts["en"]}
    rng = np.random.default_rng(SEED)
    chosen: list[str] = []
    for language in ("cs", "en"):
        pool = sorted(i for i in pairs if languages[i] == language)
        chosen += [pool[i] for i in sorted(rng.choice(len(pool), SAMPLE, replace=False))]
    return {
        "pairs_found": len(pairs),
        "excluded": dict(problems),
        "theses": [{"id": i, "language": languages[i], **pairs[i]} for i in chosen],
    }


def embed_pairs(sample: dict[str, Any]) -> Matrix:
    """Return the BGE-M3 vectors of the Czech, then the English abstracts of the sample."""
    from explorer_models_local.bge_m3 import BgeM3Params, build

    encoder = build(BgeM3Params(device="cpu"))
    texts = [thesis[side] for side in ("cs", "en") for thesis in sample["theses"]]
    vectors = np.zeros((len(texts), encoder.dimension), dtype=np.float32)
    for start in range(0, len(texts), BATCH):
        vectors[start : start + BATCH] = encoder.embed_chunks(texts[start : start + BATCH])
        print(f"  {min(start + BATCH, len(texts))}/{len(texts)} abstracts", file=sys.stderr)
    return vectors


def pair_measures(vectors: Matrix, sample: dict[str, Any]) -> dict[str, Any]:
    """Return how often an abstract finds the other abstract of its thesis, and what language adds.

    Row i is the Czech abstract of thesis i, row n + i its English one. The bonus of the
    same language is how much more similar an abstract is to the abstract of another thesis
    in its own language than to the one in the other language.
    """
    n = len(sample["theses"])
    similarities = vectors @ vectors.T
    np.fill_diagonal(similarities, -np.inf)
    twin = np.concatenate([np.arange(n, 2 * n), np.arange(n)])
    side = np.array(["cs"] * n + ["en"] * n)
    twin_similarity = similarities[np.arange(2 * n), twin]
    twin_rank = 1 + np.sum(similarities > twin_similarity[:, None], axis=1)
    # The share in the same language leaves out the twin, which is always in the other one.
    others = similarities.copy()
    others[np.arange(2 * n), twin] = -np.inf
    ranked = -np.sort(-others, axis=1)[:, :K]
    nearest = np.argsort(-others, axis=1)[:, :K]
    by_side: dict[str, Any] = {}
    for language, own, other in (("cs", 0, n), ("en", n, 0)):
        rows = np.arange(own, own + n)
        # Column j holds the abstract of thesis j in the language of the row, or in the other.
        same = similarities[own : own + n, own : own + n]
        cross = similarities[own : own + n, other : other + n]
        # The nearest theses by the mean of both, so neither language chooses them.
        theses = np.argsort(-(same + cross), axis=1)[:, :K]
        bonus = np.take_along_axis(same - cross, theses, axis=1)
        by_side[language] = {
            "same_language_share": round(float(np.mean(side[nearest[rows]] == language)), 3),
            "same_language_bonus_median": round(float(np.median(bonus)), 3),
            "twin_nearest": round(float(np.mean(twin_rank[rows] == 1)), 3),
        }
    return {
        "theses": n,
        "pairs_found": sample["pairs_found"],
        "excluded": sample["excluded"],
        "twin_nearest": round(float(np.mean(twin_rank == 1)), 3),
        "twin_rank_median": float(np.median(twin_rank)),
        "twin_similarity_median": round(float(np.median(twin_similarity)), 3),
        "nearest_other_similarity_median": round(float(np.median(ranked[:, 0])), 3),
        "tenth_other_similarity_median": round(float(np.median(ranked[:, K - 1])), 3),
        "by_abstract_language": by_side,
    }


def load_or_embed(sample: dict[str, Any]) -> Matrix:
    """Return the vectors of the sample, embedding them only when none are stored for it."""
    ids = [thesis["id"] for thesis in sample["theses"]]
    if PAIR_VECTORS_FILE.exists():
        stored = np.load(PAIR_VECTORS_FILE)
        if list(stored["ids"]) == ids:
            return stored["vectors"]
    vectors = embed_pairs(sample)
    np.savez(PAIR_VECTORS_FILE, ids=np.array(ids), vectors=vectors)
    return vectors


def percent(share: float, digits: int = 0) -> str:
    """Return a share as Czech writes a percentage, with a decimal comma and a space."""
    return f"{share * 100:.{digits}f}\u00a0%".replace(".", ",")


def draw_map(
    axes: Any, coords: npt.NDArray[np.float32], languages: Labels, areas: Labels, shares: Any
) -> None:
    """Draw map v1 with each thesis colored by its language and the areas of map v1 named."""
    from matplotlib import patheffects

    for language in ("cs", "other", "sk", "en"):
        points = coords[languages == language]
        label = f"{NAMES[language]} ({len(points):,})".replace(",", "\u00a0")
        axes.scatter(*points.T, s=3 if language == "cs" else 6, c=COLORS[language], label=label)
    outline = [patheffects.withStroke(linewidth=3, foreground="white")]
    for area in np.unique(areas):
        if area != "Unlabelled":
            x, y = np.median(coords[areas == area], axis=0)
            axes.text(x, y, area, fontsize=7, color="#5c5c5c", ha="center", path_effects=outline)
    # A few theses that lie far from all others would shrink the rest, as in map v1.
    low, high = np.percentile(coords, [0.5, 99.5], axis=0)
    low, high = low - (high - low) * 0.1, high + (high - low) * 0.1
    hidden = int(np.sum(np.any((coords < low) | (coords > high), axis=1)))
    axes.set_xlim(low[0], high[0])
    axes.set_ylim(low[1], high[1])
    english, slovak = shares["en"], shares["sk"]
    axes.set_title(
        "Mapa v1 podle jazyka práce\n"
        f"Mezi 10 nejbližšími pracemi anglické práce je {percent(english['seen'])} anglických,"
        f" po promíchání jazyků v tématech by jich bylo {percent(english['expected_in_topic'])}.\n"
        f"U slovenské práce je slovenských {percent(slovak['seen'], 1)}, po promíchání"
        f" {percent(slovak['expected_in_topic'], 1)}."
        f" Mimo výřez je {hidden} prací daleko od ostatních.",
        fontsize=9.5,
        loc="left",
    )
    axes.legend(loc="lower left", fontsize=8, frameon=False, markerscale=2)


def draw_pairs(axes: Any, pair_coords: npt.NDArray[np.float32], pairs: dict[str, Any]) -> None:
    """Draw the pool of abstracts, the Czech one as a ring and the English one as a dot in it."""
    n = pairs["theses"]
    for i in range(n):
        axes.plot(*pair_coords[[i, n + i]].T, color="#9c9c9c", linewidth=0.6, zorder=1)
    czech, english = pair_coords[:n], pair_coords[n:]
    axes.scatter(
        *czech.T, s=30, facecolors="none", edgecolors=COLORS["cs"], label="český abstrakt", zorder=2
    )
    axes.scatter(*english.T, s=7, c=COLORS["en"], label="anglický abstrakt", zorder=3)
    sides = pairs["by_abstract_language"]
    axes.set_title(
        f"Český a anglický abstrakt téže práce, {n} prací, čára spojuje abstrakty jedné práce\n"
        f"Abstrakt najde jako nejbližší druhý abstrakt své práce v {percent(pairs['twin_nearest'])}"
        " případů.\n"
        "Z dalších 10 nejbližších abstraktů je ve stejném jazyce"
        f" {percent(sides['cs']['same_language_share'])} u českých a"
        f" {percent(sides['en']['same_language_share'])} u anglických, bez vlivu jazyka 50\u00a0%.",
        fontsize=9.5,
        loc="left",
    )
    axes.legend(loc="lower left", fontsize=8, frameon=False)


def draw(
    coords: npt.NDArray[np.float32],
    languages: Labels,
    areas: Labels,
    pair_coords: npt.NDArray[np.float32],
    result: dict[str, Any],
) -> None:
    """Draw map v1 by the language of each thesis next to the map of the pairs of abstracts."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, (left, right) = plt.subplots(1, 2, figsize=(16, 8.8))
    draw_map(left, coords, languages, areas, result["neighbors"]["chunk-mean"])
    draw_pairs(right, pair_coords, result["pairs"])
    for axes in (left, right):
        # A stretched axis would change the distances that the map shows.
        axes.set_aspect("equal", adjustable="datalim")
        axes.set_axis_off()
    figure.tight_layout()
    figure.savefig(FIGURE_FILE, dpi=150)


def main() -> int:
    theses = read_theses()
    ids = [thesis.thesis_id for thesis in theses]
    languages = np.array([language_group(thesis.language) for thesis in theses])
    topics = np.load(WORK_DIR / "map-topics.npz")
    layout = np.load(WORK_DIR / "map-layout.npz")
    if list(topics["ids"]) != ids or list(layout["ids"]) != ids:
        raise SystemExit("map-topics.npz or map-layout.npz is for other theses, run topic_map.py")
    faculties = np.array([thesis.faculty or "" for thesis in theses])
    # A thesis without a topic falls in one group with the others of its faculty without one.
    topic_groups = np.where(topics["fine"] >= 0, topics["fine"].astype(str), "none " + faculties)
    groups = {"topic": topic_groups, "faculty": faculties}
    neighbors = {
        representation: same_language_shares(languages, load_graph(representation, ids)[0], groups)
        for representation in REPRESENTATIONS
    }

    if PAIRS_FILE.exists():
        sample = json.loads(PAIRS_FILE.read_text(encoding="utf-8"))
    else:
        by_id = {thesis.thesis_id: thesis.language or "" for thesis in theses}
        sample = choose_pairs(connect_dev(), by_id)
        PAIRS_FILE.write_bytes(json.dumps(sample, ensure_ascii=False).encode("utf-8"))
    vectors = load_or_embed(sample)
    result = {"k": K, "neighbors": neighbors, "pairs": pair_measures(vectors, sample)}
    RESULT_FILE.write_bytes(json.dumps(result, indent=2).encode("utf-8"))

    from umap.umap_ import UMAP

    reducer = UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=SEED)
    pair_coords = np.asarray(reducer.fit_transform(vectors), dtype=np.float32)
    draw(layout["coords2"], languages, topics["coarse"], pair_coords, result)
    print(json.dumps(result, indent=2))
    print(f"wrote {FIGURE_FILE}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
