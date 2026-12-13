"""Answer queries with an overview from the terminal and save the record of each run.

Usage (from the repository root, with the password of the dev database in
EXPLORER_DATABASE_PASSWORD):
    python experiments/07-overview/ask.py "strategická videohra" "strategy videogame"
    python experiments/07-overview/ask.py --ui-language en --data <folder> "query"
    python experiments/07-overview/ask.py --queries-file experiments/07-overview/queries.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from common import DATA_DIR, save_run
from overview import Settings, open_overview

from explorer.domain import InvalidRequest, Language


def print_run(record: dict[str, Any]) -> None:
    """Print the answer or the stop of one run, its gates and its times."""
    print(f"\n== {record['query']} ({record['answer_language']})")
    for gate in record["gates"]:
        print(f"  gate {gate['gate']}: {'pass' if gate['passed'] else 'STOP'}, {gate['reason']}")
    stopped = record["stopped"]
    if stopped:
        print(f"  {stopped['message']}")
    # Sentences that the safety check of the answer refused stay in the record only.
    if not stopped or stopped["gate"] != "safety":
        for sentence in record["sentences"]:
            print(f"  [{sentence['grade']}] {sentence['text']} {sentence['citations']}")
    print(f"  times: {record['timings']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer queries with an overview.")
    parser.add_argument("queries", nargs="*")
    parser.add_argument(
        "--queries-file", type=Path, help="a file with one query per line, # starts a comment line"
    )
    parser.add_argument("--ui-language", choices=["cs", "en"], default="cs")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--rerank-depth", type=int, default=Settings.rerank_depth)
    args = parser.parse_args()
    queries: list[str] = list(args.queries)
    if args.queries_file:
        # Notepad on Windows saves UTF-8 with a byte order mark, which utf-8-sig removes.
        lines = args.queries_file.read_text(encoding="utf-8-sig").splitlines()
        stripped = [line.strip() for line in lines]
        queries += [line for line in stripped if line and not line.startswith("#")]
    if not queries:
        parser.error("give a query or --queries-file")
    # The console of Windows writes cp1250, which lacks characters that the LLM writes.
    sys.stdout.reconfigure(encoding="utf-8")  # pyright: ignore[reportAttributeAccessIssue]
    with open_overview(Settings(rerank_depth=args.rerank_depth)) as overview:
        for query in queries:
            try:
                record = overview.answer(query, Language(args.ui_language))
            except InvalidRequest as error:
                print(f"\n== {query!r}: the search refuses it, {error}")
                continue
            path = save_run(record, args.data)
            print_run(record)
            print(f"  saved {path}")


if __name__ == "__main__":
    main()
