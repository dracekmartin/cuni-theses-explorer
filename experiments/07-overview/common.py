"""Paths and the files of runs, shared by the scripts of experiment 07."""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any

EXPERIMENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXPERIMENT_DIR.parent.parent
PROMPTS_DIR = EXPERIMENT_DIR / "prompts"
# Records hold titles and passages of theses, so they stay in data/, outside git.
DATA_DIR = REPO_ROOT / "data" / "07-overview"


def run_name(query: str, created: datetime) -> str:
    """Return the file name of a run, such as `20261213-153000-strategicka-videohra`."""
    ascii_text = unicodedata.normalize("NFKD", query).encode("ascii", "ignore").decode()
    words = re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")[:60].rstrip("-")
    return f"{created:%Y%m%d-%H%M%S}-{words or 'query'}"


def save_run(record: dict[str, Any], data_dir: Path) -> Path:
    """Write the record of one run as JSON into `data_dir/runs/` and return its path."""
    runs = data_dir / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    path = runs / f"{record['name']}.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    return path
