"""A local page with overviews: the answer, its sources and the steps behind it.

Usage (from the repository root):
    python experiments/07-overview/page.py --data <folder>          # saved runs only
    python experiments/07-overview/page.py --data <folder> --live   # also new queries
Then open http://127.0.0.1:8007/. Without `--live` the page needs neither the database nor
the API, so it can show the saved runs anywhere. With `--live` it needs both, as `ask.py`.

The page shows the text of a chunk only when the safety gate kept it, and the text of
a sentence only when it is in the answer. After a stop at a safety gate it shows no chunks,
and it never shows the reason of a safety gate. The rest stays in the record of the run.
"""

from __future__ import annotations

import argparse
import html
import json
import re
from contextlib import nullcontext
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from common import DATA_DIR, save_run
from overview import Overview, Settings, open_overview

from explorer.domain import InvalidRequest, Language

PORT = 8007
NAME = re.compile(r"\d{8}-\d{6}-[a-z0-9-]+")
STYLE = """
body { font-family: system-ui, sans-serif; max-width: 62rem; margin: 2rem auto; padding: 0 1rem;
       line-height: 1.5; color: #222; }
table { border-collapse: collapse; width: 100%; margin: .5rem 0 1rem; font-size: .9rem; }
th, td { border-bottom: 1px solid #ddd; padding: .3rem .5rem; text-align: left;
         vertical-align: top; }
.answer { font-size: 1.1rem; background: #f4f7fb; padding: 1rem; border-radius: .4rem; }
.stop { background: #fbf1e6; padding: 1rem; border-radius: .4rem; }
.pass { color: #1b6e2a; } .fail { color: #a33; }
.muted { color: #777; font-size: .9rem; }
details { margin: .2rem 0; } summary { cursor: pointer; }
input[type=text] { width: 70%; padding: .4rem; font-size: 1rem; }
"""


def esc(value: object) -> str:
    """Return the value as text that HTML shows as it is."""
    return html.escape(str(value), quote=True)


def read_record(path: Path) -> dict[str, Any] | None:
    """Return the record in `path`, or None when the page cannot show it.

    `ask.py` can be writing a record while the page reads it. Records from before the
    record got its `answer` lack fields that the page shows.
    """
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) and "answer" in record else None


def load_runs(data_dir: Path) -> list[dict[str, Any]]:
    """Return the saved records that the page can show, the newest first."""
    paths = sorted((data_dir / "runs").glob("*.json"), reverse=True)
    return [record for path in paths if (record := read_record(path)) is not None]


def stopped_by_safety(record: dict[str, Any]) -> bool:
    stopped = record.get("stopped")
    return bool(stopped) and stopped["gate"] == "safety"


def outcome(record: dict[str, Any]) -> str:
    """Return how a run ended, in a few words."""
    if record.get("answer"):
        return f"answered with {len(record['answer'])} sentences"
    stopped = record.get("stopped")
    return f"stopped at the gate of {stopped['gate']}" if stopped else "no answer"


def thesis_link(item: dict[str, Any]) -> str:
    """Return the title of a thesis as a link to DSpace, with its year and faculty."""
    details = ", ".join(str(value) for value in (item.get("year"), item.get("faculty")) if value)
    link = f"<a href='{esc(item['url'])}'>{esc(item['title'])}</a>"
    return f"{link} <span class=muted>{esc(details)}</span>"


def render_page(title: str, body: str) -> str:
    return (
        "<!DOCTYPE html><html lang=en><head><meta charset=utf-8>"
        f"<title>{esc(title)}</title><style>{STYLE}</style></head><body>{body}</body></html>"
    )


def render_index(runs: list[dict[str, Any]], live: bool) -> str:
    form = (
        "<form method=post action=/ask><input type=text name=q autofocus placeholder='a query'>"
        " <select name=ui><option value=cs>cs</option><option value=en>en</option></select>"
        " <button>Ask</button></form><p class=muted>An overview takes 20 to 50 s.</p>"
        if live
        else "<p class=muted>Saved runs only. Start the page with --live to ask new queries.</p>"
    )
    rows = "".join(
        f"<tr><td><a href='/run/{esc(run['name'])}'>{esc(run['query'])}</a></td>"
        f"<td>{esc(run['answer_language'])}</td><td>{esc(outcome(run))}</td>"
        f"<td>{esc(run['timings'].get('total', ''))} s</td><td>{esc(run['created'][:16])}</td></tr>"
        for run in runs
    )
    table = (
        "<table><tr><th>Query</th><th>Answer in</th><th>Outcome</th><th>Time</th>"
        f"<th>Created</th></tr>{rows}</table>"
    )
    return render_page("AI overview", f"<h1>AI overview</h1>{form}{table}")


def render_answer(record: dict[str, Any]) -> str:
    stopped = record.get("stopped")
    if stopped:
        return f"<p class=stop>{esc(stopped['message'])}</p>"
    sentences = record.get("answer") or []
    by_number = {c["number"]: c for c in record["candidates"] if c.get("number") is not None}
    text = " ".join(
        esc(sentence["text"])
        + "".join(f"<sup><a href='#source-{n}'>[{n}]</a></sup>" for n in sentence["citations"])
        for sentence in sentences
    )
    numbers = sorted({n for sentence in sentences for n in sentence["citations"]})
    sources = "".join(
        f"<li id=source-{n} value={n}>{thesis_link(by_number[n])}</li>" for n in numbers
    )
    return f"<p class=answer>{text}</p><h3>Sources</h3><ol>{sources}</ol>"


def gate_reason(gate: dict[str, Any]) -> str:
    """Return the reason of a gate that the page may show.

    The LLM words the reason of a safety gate itself, and it can repeat the personal data
    for which it dropped a chunk or refused an answer.
    """
    if not gate["gate"].startswith("safety"):
        return gate["reason"]
    if "dropped" in gate:
        return f"{len(gate['dropped'])} chunks dropped, the reason is in the record"
    return "the reason is in the record"


def render_gates(record: dict[str, Any]) -> str:
    items = "".join(
        f"<li><span class={'pass' if gate['passed'] else 'fail'}>"
        f"{'pass' if gate['passed'] else 'stop'}</span> <b>{esc(gate['gate'])}</b>: "
        f"{esc(gate_reason(gate))}</li>"
        for gate in record["gates"]
    )
    return f"<h2>Gates</h2><ol>{items}</ol>"


def render_results(record: dict[str, Any]) -> str:
    rows = "".join(
        f"<tr><td>{rank}</td><td>{thesis_link(result)}</td><td>{esc(result['score'])}</td></tr>"
        for rank, result in enumerate(record.get("results", []), start=1)
    )
    return (
        "<h2>1. Search</h2><p class=muted>The first theses of the search, by the cosine of"
        f" BGE-M3.</p><table><tr><th>#</th><th>Thesis</th><th>Cosine</th></tr>{rows}</table>"
    )


def render_candidates(record: dict[str, Any]) -> str:
    title = "<h2>2. Chunks and citations</h2>"
    # The reranker ranks the chunks that come closest to a refused query, and a list of
    # them would point to the passages that the safety gate stands in front of.
    if stopped_by_safety(record):
        return f"{title}<p class=muted>Not shown after a stop at the safety gate.</p>"
    # The text of a chunk appears only after the safety gate has checked it.
    checked = any(gate["gate"] == "safety of the chunks" for gate in record["gates"])
    threshold = record["settings"]["min_chunk_score"]
    rows = []
    for candidate in record.get("candidates", []):
        number = candidate.get("number")
        if candidate.get("dropped"):
            rows.append("<tr><td></td><td colspan=4>a chunk dropped by the safety gate</td></tr>")
            continue
        text = ""
        if checked and number is not None:
            text = f"<details><summary>text</summary>{esc(candidate['text'])}</details>"
        rows.append(
            f"<tr><td>{esc(number or '')}</td><td>{thesis_link(candidate)}{text}</td>"
            f"<td>{esc(candidate['dense_score'])}</td><td>{esc(candidate['rerank_score'])}</td>"
            f"<td>{'chosen' if number is not None else 'not chosen'}</td></tr>"
        )
    return (
        f"{title}<p class=muted>The best chunks of the first theses, scored again by the"
        f" reranker. Chosen: a score of at least {esc(threshold)}.</p>"
        "<table><tr><th>#</th><th>Thesis</th><th>Cosine</th><th>Reranker</th><th>State</th>"
        f"</tr>{''.join(rows)}</table>"
    )


def render_sentences(record: dict[str, Any]) -> str:
    # After a stop at the safety gate even the reasons of the verifier can repeat what the
    # gate refused.
    if not record["sentences"] or stopped_by_safety(record):
        return ""
    # Only the sentences of the answer passed the safety check of the answer.
    shown = {sentence["text"] for sentence in record.get("answer") or []}
    rows = "".join(
        f"<tr><td>{esc(sentence['text']) if sentence['text'] in shown else '(not shown)'}</td>"
        f"<td>{esc(sentence['citations'])}</td>"
        f"<td class={'pass' if sentence['grade'] != 'none' else 'fail'}>{esc(sentence['grade'])}"
        f"</td><td>{esc(sentence['reason'])}</td></tr>"
        for sentence in record["sentences"]
    )
    return (
        "<h2>3. Sentences and their verification</h2><table><tr><th>Sentence</th>"
        f"<th>Cites</th><th>Grade</th><th>Reason</th></tr>{rows}</table>"
    )


def render_calls(record: dict[str, Any]) -> str:
    rows = []
    for call in record["llm_calls"]:
        answers = call["answers"]
        last = answers[-1] if answers else {}
        tokens = sum((answer.get("usage") or {}).get("total_tokens", 0) for answer in answers)
        rows.append(
            f"<tr><td>{esc(call['step'])}</td><td>{esc(call['seconds'])} s</td>"
            f"<td>{len(answers)}</td><td>{tokens}</td><td>{esc(last.get('model', ''))}</td>"
            f"<td>{esc(call.get('error', ''))}</td></tr>"
        )
    return (
        f"<h2>4. LLM calls</h2><p class=muted>Prompts and answers are in runs/{esc(record['name'])}"
        ".json.</p><table><tr><th>Step</th><th>Time</th><th>Answers</th><th>Tokens</th>"
        f"<th>Model</th><th>Error</th></tr>{''.join(rows)}</table>"
    )


def render_run(record: dict[str, Any]) -> str:
    timings = ", ".join(f"{step} {seconds} s" for step, seconds in record["timings"].items())
    head = (
        f"<p><a href='/'>all runs</a></p><h1>{esc(record['query'])}</h1>"
        f"<p class=muted>Answer in {esc(record['answer_language'])}, UI in"
        f" {esc(record['ui_language'])}, {esc(record['created'])}. Time: {esc(timings)}.</p>"
    )
    steps = (
        render_results(record)
        + render_candidates(record)
        + render_sentences(record)
        + render_calls(record)
    )
    body = head + render_answer(record) + render_gates(record) + steps
    return render_page(record["query"], body)


class PageServer(HTTPServer):
    """Serves the page of the saved runs and, with an overview, asks new queries."""

    def __init__(self, port: int, data_dir: Path, overview: Overview | None) -> None:
        super().__init__(("127.0.0.1", port), Handler)
        self.data_dir = data_dir
        self.overview = overview


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        app = self._app()
        path = urlsplit(self.path).path
        if not self._from_this_page():
            self._send(HTTPStatus.FORBIDDEN, render_page("Forbidden", "<p>Forbidden.</p>"))
        elif path == "/":
            self._send(HTTPStatus.OK, render_index(load_runs(app.data_dir), bool(app.overview)))
        elif (
            path.startswith("/run/")
            and NAME.fullmatch(name := path.removeprefix("/run/"))
            and (record := read_record(app.data_dir / "runs" / f"{name}.json")) is not None
        ):
            self._send(HTTPStatus.OK, render_run(record))
        else:
            self._send(HTTPStatus.NOT_FOUND, render_page("Not found", "<p>Not found.</p>"))

    def do_POST(self) -> None:
        app = self._app()
        if not self._from_this_page():
            self._send(HTTPStatus.FORBIDDEN, render_page("Forbidden", "<p>Forbidden.</p>"))
            return
        if urlsplit(self.path).path != "/ask" or app.overview is None:
            self._send(HTTPStatus.NOT_FOUND, render_page("Not found", "<p>Not found.</p>"))
            return
        back = "<p><a href='/'>back</a></p>"
        try:
            length = int(self.headers.get("Content-Length") or 0)
            form = parse_qs(self.rfile.read(length).decode("utf-8"))
            query = form.get("q", [""])[0].strip()
            record = app.overview.answer(query, Language(form.get("ui", ["cs"])[0]))
        except (InvalidRequest, ValueError) as error:
            body = f"{back}<p class=stop>{esc(error)}</p>"
            self._send(HTTPStatus.BAD_REQUEST, render_page("Refused", body))
            return
        except Exception as error:
            # The database or the network can fail during an overview of half a minute,
            # and the browser should then get a page, not a dropped connection.
            body = f"{back}<p class=stop>The overview failed: {esc(type(error).__name__)}</p>"
            self._send(HTTPStatus.INTERNAL_SERVER_ERROR, render_page("Failed", body))
            raise
        save_run(record, app.data_dir)
        self.send_response(HTTPStatus.SEE_OTHER)
        self.send_header("Location", f"/run/{record['name']}")
        self.end_headers()

    def _app(self) -> PageServer:
        assert isinstance(self.server, PageServer)
        return self.server

    def _from_this_page(self) -> bool:
        """Tell whether the request names this server as its host and comes from its page.

        Another web site open in the same browser could otherwise send queries to the live
        page, or read its runs through a DNS name that points to 127.0.0.1.
        """
        port = self._app().server_address[1]
        own = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in own and (
            origin is None or urlsplit(origin).netloc in own
        )

    def _send(self, status: HTTPStatus, page: str) -> None:
        body = page.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve a page with overviews.")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--live", action="store_true", help="also answer new queries")
    args = parser.parse_args()
    with open_overview(Settings()) if args.live else nullcontext(None) as overview:
        server = PageServer(args.port, args.data, overview)
        print(f"http://127.0.0.1:{args.port}/ over {args.data}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()


if __name__ == "__main__":
    main()
