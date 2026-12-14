"""Calls to gpt-oss-120b at e-INFRA CZ, with every answer saved on disk.

Each answer goes to its own JSON file named by a hash of the model, the system prompt
and the prompt, together with the prompt and the model that answered. A rerun with the
same prompts reads the files and sends nothing, so it costs no requests and gives the
same answers.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from common import REPO_ROOT

MODEL = "gpt-oss-120b"
API_BASE = "https://llm.ai.e-infra.cz/v1/"
# e-INFRA allows 4 parallel requests per key. The fourth stays free for another
# process with the same key.
WORKERS = 3
# Tries per prompt when the answer is not the expected JSON.
ATTEMPTS = 3
# Pauses between tries after a failure of the API.
WAITS = (10, 20, 40, 60, 90)

Answer = dict[str, Any]


def load_api_key() -> str:
    key = os.environ.get("EINFRA_API_KEY")
    env_file = REPO_ROOT / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            if line.strip().startswith("EINFRA_API_KEY="):
                key = line.split("=", 1)[1].strip().strip("\"'")
    if not key:
        raise SystemExit("EINFRA_API_KEY is missing: put it into .env in the repository root")
    return key


def make_client() -> Any:
    from openai import OpenAI

    # The client's own retries would multiply the tries of _complete.
    return OpenAI(base_url=API_BASE, api_key=load_api_key(), timeout=180, max_retries=0)


def parse_json(content: str) -> Answer | None:
    """The JSON object from the first { to the last } of the answer, or None.

    The model sometimes wraps the object in a sentence.
    """
    start, end = content.find("{"), content.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        parsed = json.loads(content[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _complete(client: Any, messages: list[dict[str, str]]) -> Any:
    """One chat completion, waiting out rate limits and transient failures of the API."""
    import openai

    for wait in (*WAITS, None):
        try:
            return client.chat.completions.create(
                model=MODEL, messages=messages, temperature=0.2, max_tokens=3000
            )
        except (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError):
            if wait is None:
                break
            time.sleep(wait)
    raise SystemExit("the LLM API keeps failing, try again later")


def answer_file(folder: Path, system: str, prompt: str) -> Path:
    digest = hashlib.sha256(f"{MODEL}\n{system}\n{prompt}".encode()).hexdigest()[:16]
    return folder / f"{digest}.json"


def ask(
    client: Any,
    folder: Path,
    system: str,
    prompt: str,
    is_valid: Callable[[Answer], bool],
    **extra: Any,
) -> Answer:
    """A parsed JSON answer that passes ``is_valid``, read from disk when it was saved before.

    Raises SystemExit when the model gives no valid answer in ``ATTEMPTS`` tries, so a
    prototype never shows a made-up fallback in place of the model's answer. Each rejected
    answer goes to ``rejected/`` in ``folder`` and is never read back. The extra
    fields in the file are those of the run that asked first.
    """
    path = answer_file(folder, system, prompt)
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if is_valid(cached["parsed"]):
            return cached["parsed"]
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    for attempt in range(1, ATTEMPTS + 1):
        response = _complete(client, messages)
        content = response.choices[0].message.content or ""
        parsed = parse_json(content)
        record = {
            "requested_model": MODEL,
            "model": response.model,
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "attempt": attempt,
            "finish_reason": response.choices[0].finish_reason,
            **extra,
            "system": system,
            "prompt": prompt,
            "content": content,
            "parsed": parsed,
        }
        if parsed is not None and is_valid(parsed):
            _save(path, record)
            return parsed
        # A rejected answer is an output of the model too, and it shows why a prompt fails.
        _save(_free_path(folder / "rejected", path.stem), record)
    raise SystemExit(f"no valid answer after {ATTEMPTS} attempts to this prompt:\n{prompt}")


def _free_path(folder: Path, stem: str) -> Path:
    """Return the first `<stem>-<n>.json` in `folder` that is free, so none is overwritten."""
    number = 1
    while (folder / f"{stem}-{number}.json").exists():
        number += 1
    return folder / f"{stem}-{number}.json"


def _save(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # A run stopped in the middle of a write leaves no broken file behind.
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    partial.replace(path)


def ask_all(
    folder: Path,
    system: str,
    prompts: Iterable[tuple[str, dict[str, Any]]],
    is_valid: Callable[[Answer], bool],
) -> list[Answer]:
    """Answers to many prompts in their order, at most ``WORKERS`` requests at a time.

    Each prompt comes with extra fields that are saved next to its answer, such as the
    id of the topic it names.
    """
    client = make_client()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [
            pool.submit(ask, client, folder, system, prompt, is_valid, **extra)
            for prompt, extra in prompts
        ]
        try:
            return [future.result() for future in futures]
        except BaseException:
            # Without this, the pool would wait for every other prompt to fail too.
            pool.shutdown(wait=False, cancel_futures=True)
            raise
