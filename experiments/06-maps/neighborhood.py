"""Build the neighborhood page: one HTML file to walk from a thesis to its nearest theses.

The page shows a thesis in the middle and its 10 nearest theses around it, closer the more
similar they are. A click on a neighbor shows why the two are similar, and a double click
walks on to it. All 5,010 theses can be walked,
because the page holds the 10 nearest of every thesis for three representations, and a
switch shows how the neighbors change with the representation. The explanations of
explain_edges.py come with the page, so the edges of the sample theses show what both
theses share, the check of every claim and the chunk pairs behind it.

The page draws with sigma.js on graphology. Both libraries go into the page, so it opens
without a server and without the internet. They come once from jsDelivr into
data/06-maps/vendor/, and their SHA-256 must match the pinned versions.

Run from the repository root after topic_map.py and explain_edges.py:

    uv run python experiments/06-maps/neighborhood.py
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from common import WORK_DIR, Thesis, load_graph, read_theses

SHOWN = 10
# The label of each representation in the switch, and the meaning of its similarity.
REPRESENTATIONS = {
    "chunk-mean": ("průměru pasáží", "Podobnost: kosinus průměrných vektorů pasáží."),
    "title-abstract": ("názvu a abstraktu", "Podobnost: kosinus vektorů názvu s abstraktem."),
    "chunk-pairs": (
        "dvojic pasáží",
        "Podobnost: průměr tří nejlepších shod pasáží, každá snížená o svůj průměr přes"
        " 100 nejbližších prací. Jiná stupnice než kosinus.",
    ),
}
VENDOR = {
    "GRAPHOLOGY": (
        "https://cdn.jsdelivr.net/npm/graphology@0.26.0/dist/graphology.umd.min.js",
        "dc337efa23903f61e064c8e7e7f93a429e6855dccfc2458802b4ed30c621c087",
    ),
    "SIGMA": (
        "https://cdn.jsdelivr.net/npm/sigma@4.1.0/dist/sigma.min.js",
        "537c7204b3dcddcebf3ca6952c2623e11885e1376c145ec4c88498188b0baa27",
    ),
}
VENDOR_DIR = WORK_DIR / "vendor"
TEMPLATE = Path(__file__).with_name("neighborhood_template.html")
PAGE_FILE = WORK_DIR / "neighborhood.html"


def vendor_script(name: str) -> str:
    """Return the pinned library `name`, downloaded once and checked by its SHA-256."""
    url, digest = VENDOR[name]
    path = VENDOR_DIR / url.rsplit("/", 1)[1]
    if not path.exists():
        VENDOR_DIR.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as response:
            path.write_bytes(response.read())
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise SystemExit(f"{path} is not the pinned file, delete it and run again")
    script = content.decode("utf-8")
    if "</script" in script:
        raise SystemExit(f"{path} would end its script element early")
    return script


def topic_names(ids: list[str]) -> list[str | None]:
    """Return the name of the map topic of each thesis, None for a thesis without one."""
    with np.load(WORK_DIR / "map-topics.npz") as stored:
        if stored["ids"].tolist() != ids:
            raise SystemExit("map-topics.npz is of other theses, run topic_map.py again")
        assignment = stored["fine"].tolist()
    topics = json.loads((WORK_DIR / "map-topics.json").read_text(encoding="utf-8"))["topics"]
    names = {topic["topic"]: topic["label"] for topic in topics}
    return [names.get(topic) for topic in assignment]


def thesis_row(thesis: Thesis, topic: str | None) -> list[Any]:
    # DSpace keeps HTML entities such as &quot; in some titles. The page shows plain text.
    return [
        html.unescape(thesis.title),
        thesis.faculty,
        thesis.year,
        thesis.thesis_type,
        thesis.language,
        thesis.url,
        topic,
    ]


def graphs(ids: list[str]) -> dict[str, Any]:
    result = {}
    for representation, (label, scale) in REPRESENTATIONS.items():
        neighbors, similarities = load_graph(representation, ids)
        result[representation] = {
            "label": label,
            "scale": scale,
            "neighbors": neighbors[:, :SHOWN].tolist(),
            "similarities": np.round(similarities[:, :SHOWN].astype(float), 3).tolist(),
        }
    return result


def explanations(ids: list[str]) -> tuple[str, list[int], dict[str, Any]]:
    """Return the model, the sample theses and the explained edges keyed by "a|b" rows."""
    stored = json.loads((WORK_DIR / "explanations.json").read_text(encoding="utf-8"))
    row_of = {thesis_id: row for row, thesis_id in enumerate(ids)}
    edges: dict[str, Any] = {}
    samples: list[int] = []
    for edge in stored["edges"]:
        if edge["a"] not in row_of or edge["b"] not in row_of:
            raise SystemExit("explanations.json is of other theses, run explain_edges.py again")
        a, b = row_of[edge["a"]], row_of[edge["b"]]
        if a not in samples:
            samples.append(a)
        edges[f"{a}|{b}"] = {**edge, "a": a, "b": b}
    return stored["model"], samples, edges


def build_page(theses: list[Thesis]) -> str:
    ids = [thesis.thesis_id for thesis in theses]
    model, samples, edges = explanations(ids)
    data = {
        "theses": [thesis_row(t, name) for t, name in zip(theses, topic_names(ids), strict=True)],
        "graphs": graphs(ids),
        "model": model,
        "samples": samples,
        "explanations": edges,
    }
    parts = {name: vendor_script(name) for name in VENDOR}
    # A "<" can stand only inside a JSON string, and as an escape it cannot start "</script"
    # or "<!--", which would change where the HTML parser ends the script element.
    parts["DATA"] = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    template = TEMPLATE.read_text(encoding="utf-8")
    # One pass, so that a placeholder inside the inserted text stays as it is.
    return re.sub(r"__(GRAPHOLOGY|SIGMA|DATA)__", lambda match: parts[match[1]], template)


def main() -> int:
    page = build_page(read_theses())
    PAGE_FILE.write_bytes(page.encode("utf-8"))
    print(f"{PAGE_FILE} ({len(page.encode('utf-8')) / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
