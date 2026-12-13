"""Map v1: a topic map of the theses with labels from an LLM, as one static HTML file.

The layout comes from the neighbor graph of a representation, not from its vectors, so
a different representation only has to write its own graph. UMAP lays the graph out
twice: in five dimensions for clustering and in two for the picture. HDBSCAN, run by
BERTopic, finds the fine topics in the five dimensions, and BERTopic's c-TF-IDF picks
their most typical words from titles and abstracts. Ward linkage of the topic centers
merges the fine topics into coarse ones. gpt-oss-120b names every fine topic from its
words and the titles nearest its center, then every coarse topic from the names of its
fine topics.

The map shows titles, faculties, years and thesis types, all public in DSpace, and no
names of people. A click on a point opens the thesis in DSpace.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import dataclass
from typing import cast

import numpy as np
from common import (
    GRAPH_K,
    WORK_DIR,
    Thesis,
    graph_file,
    load_graph,
    load_vectors,
    normalize_rows,
    read_theses,
)
from llm import Answer, ask_all

REPRESENTATION = "chunk-mean"
SEED = 6
# UMAP's default. The graph holds 30 neighbors, and the layout takes the thesis itself
# and its first 14.
LAYOUT_NEIGHBORS = 15
# Dimensions and min_dist of each UMAP run: tight clusters for HDBSCAN, some room
# between the points in the picture.
LAYOUT_RUNS = ((5, 0.0), (2, 0.1))
MIN_TOPIC_SIZE = 15
# HDBSCAN's default equals MIN_TOPIC_SIZE and left a third of the theses as noise.
MIN_SAMPLES = 5
COARSE_TOPICS = 16
KEYWORDS = 10
CENTER_TITLES = 8
LAYOUT_FILE = WORK_DIR / "map-layout.npz"
TOPICS_FILE = WORK_DIR / "map-topics.json"
MAP_FILE = WORK_DIR / "map-v1.html"
LABELS_DIR = WORK_DIR / "llm" / "topic-labels"
NOISE = "Unlabelled"
FINE_SYSTEM = (
    "Pojmenováváš skupiny závěrečných prací Univerzity Karlovy na tematické mapě. "
    "Název je česky, krátký a srozumitelný studentovi jiného oboru. "
    'Odpovídáš jen objektem JSON {"label": "..."}.'
)
COARSE_SYSTEM = (
    "Pojmenováváš širší oblasti tematické mapy závěrečných prací Univerzity Karlovy. "
    "Název je česky, obecnější než názvy podskupin a vejde se na mapu. "
    'Odpovídáš jen objektem JSON {"label": "..."}.'
)


@dataclass(frozen=True)
class Topic:
    """A fine topic: theses that HDBSCAN put into one cluster."""

    topic_id: int
    members: list[int]
    keywords: list[str]
    center_titles: list[str]
    faculties: list[tuple[str, int]]


def knn_from_graph(
    neighbors: np.ndarray, similarities: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """The first ``k`` neighbors as UMAP expects them, each point first among its own.

    UMAP could cut a wider graph itself, but numba then rejects the sliced arrays.
    """
    rows = np.arange(len(neighbors))[:, None]
    indices = np.hstack([rows, neighbors[:, : k - 1]]).astype(np.int64)
    distances = np.hstack([np.zeros(rows.shape), 1.0 - similarities[:, : k - 1]])
    return np.ascontiguousarray(indices), np.ascontiguousarray(distances, dtype=np.float32)


def lay_out(ids: list[str], vectors: np.ndarray, force: bool) -> tuple[np.ndarray, np.ndarray]:
    """Five-dimensional and two-dimensional UMAP coordinates of the theses, saved on disk.

    The saved layout is used again only when it is newer than the graph and was made
    with the same settings for the same theses.
    """
    settings = f"{REPRESENTATION} {LAYOUT_NEIGHBORS} {SEED} {LAYOUT_RUNS}"
    graph_time = graph_file(REPRESENTATION).stat().st_mtime
    if LAYOUT_FILE.exists() and LAYOUT_FILE.stat().st_mtime > graph_time and not force:
        with np.load(LAYOUT_FILE) as saved:
            same = "settings" in saved and str(saved["settings"]) == settings
            if same and saved["ids"].tolist() == ids:
                return saved["coords5"], saved["coords2"]
    from umap.umap_ import UMAP

    neighbors, similarities = load_graph(REPRESENTATION, ids)
    indices, distances = knn_from_graph(neighbors, similarities, LAYOUT_NEIGHBORS)
    coords = {}
    for dims, min_dist in LAYOUT_RUNS:
        started = time.perf_counter()
        reducer = UMAP(
            n_neighbors=LAYOUT_NEIGHBORS,
            n_components=dims,
            min_dist=min_dist,
            metric="cosine",
            random_state=SEED,
            precomputed_knn=(indices, distances, None),
        )
        coords[dims] = np.asarray(reducer.fit_transform(vectors), dtype=np.float32)
        print(f"UMAP to {dims} dimensions: {time.perf_counter() - started:.0f} s")
    np.savez(LAYOUT_FILE, ids=ids, settings=settings, coords5=coords[5], coords2=coords[2])
    return coords[5], coords[2]


def document_of(thesis: Thesis) -> str:
    return f"{thesis.title}\n\n{thesis.abstract}" if thesis.abstract else thesis.title


def find_topics(
    theses: list[Thesis], vectors: np.ndarray, coords5: np.ndarray
) -> tuple[np.ndarray, list[Topic]]:
    """Fine topic of every thesis (-1 for noise) and the topics with their typical words."""
    from bertopic import BERTopic
    from bertopic.dimensionality import BaseDimensionalityReduction
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer

    # BERTopic fits the vectorizer on one document per topic, so max_df counts topics.
    # There is no Czech stop list in scikit-learn. Dropping the words of more than a fifth
    # of the topics removes Czech function words and "práce" instead.
    vectorizer = CountVectorizer(
        stop_words="english", max_df=0.2, token_pattern=r"(?u)\b[^\W\d_]{3,}\b"
    )
    model = BERTopic(
        umap_model=BaseDimensionalityReduction(),
        hdbscan_model=HDBSCAN(min_cluster_size=MIN_TOPIC_SIZE, min_samples=MIN_SAMPLES),
        vectorizer_model=vectorizer,
        # In the English mode BERTopic deletes every character outside ASCII.
        language="multilingual",
        top_n_words=KEYWORDS,
    )
    assignment, _ = model.fit_transform([document_of(t) for t in theses], embeddings=coords5)
    assignment = np.asarray(assignment)
    topics = []
    for topic_id in sorted(set(assignment.tolist()) - {-1}):
        members = np.flatnonzero(assignment == topic_id)
        center = vectors[members].mean(axis=0)
        nearest = members[np.argsort(-(vectors[members] @ center))[:CENTER_TITLES]]
        # The stub says Mapping, but BERTopic returns (word, weight) pairs, or False.
        words = cast("list[tuple[str, float]]", model.get_topic(topic_id) or [])
        faculties = Counter(theses[i].faculty or "?" for i in members).most_common(3)
        topics.append(
            Topic(
                topic_id=topic_id,
                members=members.tolist(),
                keywords=[word for word, _ in words],
                center_titles=[theses[i].title for i in nearest],
                faculties=faculties,
            )
        )
    return assignment, topics


def group_topics(topics: list[Topic], coords5: np.ndarray) -> dict[int, int]:
    """Coarse group of every fine topic, by Ward linkage of the topic centers on the map."""
    from scipy.cluster.hierarchy import fcluster, linkage

    centers = np.array([coords5[topic.members].mean(axis=0) for topic in topics])
    groups = fcluster(linkage(centers, method="ward"), t=COARSE_TOPICS, criterion="maxclust")
    return {topic.topic_id: int(group) for topic, group in zip(topics, groups, strict=True)}


def distinct(names: dict[int, str]) -> dict[int, str]:
    """The names with a number added to repeated ones.

    The map places one label per distinct text, so two topics with one name would get
    a single label between them.
    """
    used: set[str] = set()
    result = {}
    for key, name in names.items():
        candidate, number = name, 1
        while candidate in used:
            number += 1
            candidate = f"{name} {number}"
        used.add(candidate)
        result[key] = candidate
    return result


def has_label(answer: Answer) -> bool:
    label = answer.get("label")
    return isinstance(label, str) and 0 < len(label.strip()) <= 60


def fine_prompt(topic: Topic) -> str:
    faculties = ", ".join(f"{name} {count}" for name, count in topic.faculties)
    titles = "\n".join(f"- {title}" for title in topic.center_titles)
    return (
        f"Skupina má {len(topic.members)} prací. Nejčastější fakulty: {faculties}.\n"
        f"Nejtypičtější slova z názvů a abstraktů: {', '.join(topic.keywords)}.\n"
        f"Názvy prací nejblíž středu skupiny:\n{titles}\n\n"
        "Navrhni název tématu skupiny, dvě až pět slov. Nepoužívej obecná slova "
        "jako „práce“, „analýza“ nebo „studie“."
    )


def coarse_prompt(fine: list[tuple[str, int]]) -> str:
    lines = "\n".join(f"- {label} ({size} prací)" for label, size in fine)
    return (
        f"Tyto podskupiny tvoří jednu oblast mapy:\n{lines}\n\n"
        "Navrhni název celé oblasti, jedno až tři slova."
    )


def name_topics(
    topics: list[Topic], groups: dict[int, int]
) -> tuple[dict[int, str], dict[int, str]]:
    """Names of the fine topics and of the coarse groups from gpt-oss-120b."""
    answers = ask_all(
        LABELS_DIR / "fine",
        FINE_SYSTEM,
        [(fine_prompt(t), {"topic": t.topic_id}) for t in topics],
        has_label,
    )
    fine = distinct({t.topic_id: a["label"].strip() for t, a in zip(topics, answers, strict=True)})
    members: dict[int, list[Topic]] = {}
    for topic in topics:
        members.setdefault(groups[topic.topic_id], []).append(topic)
    group_ids = sorted(members)
    answers = ask_all(
        LABELS_DIR / "coarse",
        COARSE_SYSTEM,
        [
            (
                coarse_prompt(
                    [
                        (fine[t.topic_id], len(t.members))
                        for t in sorted(members[g], key=lambda t: -len(t.members))
                    ]
                ),
                {"group": g},
            )
            for g in group_ids
        ],
        has_label,
    )
    coarse = distinct({g: a["label"].strip() for g, a in zip(group_ids, answers, strict=True)})
    return fine, coarse


def label_layers(
    assignment: np.ndarray, groups: dict[int, int], fine: dict[int, str], coarse: dict[int, str]
) -> tuple[np.ndarray, np.ndarray]:
    fine_layer = np.array([fine.get(int(t), NOISE) for t in assignment], dtype=object)
    coarse_layer = np.array(
        [coarse[groups[int(t)]] if t >= 0 else NOISE for t in assignment], dtype=object
    )
    return fine_layer, coarse_layer


def render(
    theses: list[Thesis], coords2: np.ndarray, layers: tuple[np.ndarray, np.ndarray]
) -> None:
    import datamapplot
    import pandas as pd

    points = pd.DataFrame(
        {
            "url": [t.url for t in theses],
            "faculty": [t.faculty for t in theses],
            "year": [t.year for t in theses],
            "thesis_type": [t.thesis_type for t in theses],
            "language": [t.language for t in theses],
        }
    )
    years = points["year"].to_numpy()
    # On a number axis the years show as 2.006k. Text that a browser parses as a date,
    # "2006" included, gets a date axis with Jan 2006. The text '06 is no date, and
    # within one century, as in the corpus, it sorts in the order of the years.
    year_names = pd.Series([f"\u2019{year % 100:02d}" for year in years])
    plot = datamapplot.create_interactive_plot(
        coords2,
        *layers,
        hover_text=[t.title for t in theses],
        extra_point_data=points,
        hover_text_html_template=(
            "<div style='max-width:420px'><b>{hover_text}</b></div>"
            "<div>{faculty}, {thesis_type}, {year}, jazyk {language}</div>"
        ),
        on_click="window.open('{url}', '_blank')",
        enable_search=True,
        histogram_data=year_names,
        # One bin more than years: the histogram keeps one bin for "Other".
        histogram_n_bins=len(set(year_names)) + 1,
        histogram_settings={"histogram_title": "Rok obhajoby"},
        colormaps={
            "Fakulta": points["faculty"].to_numpy(),
            "Typ práce": points["thesis_type"].to_numpy(),
            "Jazyk": points["language"].to_numpy(),
            "Rok": years,
        },
        title="Mapa závěrečných prací UK",
        sub_title=(
            f"{len(theses)} prací ve verzi v1 korpusu. Popisky navrhl gpt-oss-120b. "
            "Klik na bod otevře práci v DSpace."
        ),
        noise_label=NOISE,
        enable_topic_tree=True,
        topic_tree_kwds={"title": "Témata"},
        # Theses with broken text from the PDF lie far from the rest. The first view
        # leaves them out, and zooming out shows them.
        initial_zoom_fraction=0.995,
        inline_data=True,
        offline_mode=True,
    )
    plot.save(str(MAP_FILE))


def summarize(
    assignment: np.ndarray, topics: list[Topic], fine: dict[int, str], coarse: dict[int, str]
) -> dict[str, object]:
    sizes = [len(topic.members) for topic in topics]
    # A topic is shared by faculties when no faculty holds two thirds of its theses.
    shared = [t for t in topics if t.faculties[0][1] < 2 / 3 * len(t.members)]
    return {
        "theses": len(assignment),
        "noise": int((assignment < 0).sum()),
        "fine_topics": len(topics),
        "coarse_topics": len(coarse),
        "topic_size_median": float(np.median(sizes)),
        "topic_size_max": max(sizes),
        "topics_shared_by_faculties": len(shared),
        "fine_labels": [fine[t.topic_id] for t in topics],
        "coarse_labels": sorted(coarse.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Map v1: topic map with LLM labels as HTML.")
    parser.add_argument("--force", action="store_true", help="compute the UMAP layout again")
    args = parser.parse_args()
    if GRAPH_K < LAYOUT_NEIGHBORS:
        raise SystemExit("the neighbor graph is smaller than the UMAP neighborhood")
    theses = read_theses()
    ids = [thesis.thesis_id for thesis in theses]
    vectors = normalize_rows(load_vectors(REPRESENTATION, ids))
    coords5, coords2 = lay_out(ids, vectors, args.force)
    assignment, topics = find_topics(theses, vectors, coords5)
    groups = group_topics(topics, coords5)
    fine, coarse = name_topics(topics, groups)
    layers = label_layers(assignment, groups, fine, coarse)
    render(theses, coords2, layers)
    summary = summarize(assignment, topics, fine, coarse)
    topics_out = [
        {
            "topic": t.topic_id,
            "label": fine[t.topic_id],
            "group": groups[t.topic_id],
            "group_label": coarse[groups[t.topic_id]],
            "size": len(t.members),
            "keywords": t.keywords,
            "faculties": t.faculties,
            "center_titles": t.center_titles,
        }
        for t in topics
    ]
    TOPICS_FILE.write_text(
        json.dumps({"summary": summary, "topics": topics_out}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    np.savez(WORK_DIR / "map-topics.npz", ids=ids, fine=assignment, coarse=layers[1].astype(str))
    print(json.dumps({k: v for k, v in summary.items() if "labels" not in k}, indent=1))
    print(f"map: {MAP_FILE}")


if __name__ == "__main__":
    main()
