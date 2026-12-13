"""The client of gpt-oss-120b on e-INFRA CZ, which returns every call for the record of a run.

The model can change on the server without notice, so the record of a call keeps the
prompt and every answer that came back, each with the name of the model that gave it.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Literal

import openai
from common import PROMPTS_DIR, REPO_ROOT
from openai import OpenAI

API_BASE = "https://llm.ai.e-infra.cz/v1/"
MODEL = "gpt-oss-120b"
# Requests in total for an answer that parses and passes the validator of the caller.
ATTEMPTS = 3
# Waits in seconds before a request is sent again after a rate limit, a lost connection or
# an error of the server. The client of openai retries nothing itself, so every request
# that went out shows in the times of the record.
API_WAITS = (5, 10, 20, 40, 60)
PLACEHOLDER = re.compile(r"\{(\w+)\}")

type Validator = Callable[[dict[str, Any]], bool]
# How long gpt-oss reasons before it answers.
type Effort = Literal["low", "medium", "high"]


def load_api_key() -> str:
    """Return the key from `EINFRA_API_KEY`, or else from a line `EINFRA_API_KEY=<key>` of a `.env`.

    It reads the `.env` of the repository root first, then those of the folders above it.
    A worktree lies under `.claude/worktrees/` of the main checkout, so it finds the `.env`
    of the main checkout that way.
    """
    key = os.environ.get("EINFRA_API_KEY")
    if key:
        return key
    for folder in (REPO_ROOT, *REPO_ROOT.parents):
        env_file = folder / ".env"
        if not env_file.exists():
            continue
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            if line.strip().startswith("EINFRA_API_KEY="):
                key = line.split("=", 1)[1].strip().strip("\"'")
                if key:
                    return key
    raise SystemExit("EINFRA_API_KEY is missing: put it into .env in the repository root")


def fill_prompt(name: str, **values: str) -> str:
    """Return the prompt template `prompts/<name>.txt` with each `{key}` replaced by its value.

    One pass replaces the placeholders, so a value that holds `{language}`, such as a passage
    with code, stays as it is. Braces of other words, such as the JSON of a template, stay.
    """
    text = (PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf-8")
    return PLACEHOLDER.sub(lambda m: values.get(m.group(1), m.group(0)), text).strip()


def parse_json(content: str) -> dict[str, Any] | None:
    """Return the first JSON object in an answer, or None when the answer holds none.

    For example `Sure {see below}: {"answer": "yes"}` gives `{"answer": "yes"}`.
    """
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", content):
        try:
            parsed, _ = decoder.raw_decode(content, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


class LLM:
    """Asks gpt-oss-120b for answers in JSON. The caller limits the requests at once."""

    def __init__(self, api_key: str) -> None:
        self._client = OpenAI(base_url=API_BASE, api_key=api_key, timeout=180, max_retries=0)

    def ask_json(
        self,
        step: str,
        prompt: str,
        valid: Validator,
        *,
        effort: Effort = "low",
        max_tokens: int = 2000,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """Return the parsed answer and the record of the call.

        The answer is None when no attempt gave valid JSON, or when the API failed for good,
        for example with an unknown model or a refused key. The record then holds the error,
        so one failed call stops a run at a gate and does not end the program. `step` names
        the step of the pipeline in the record, such as `verify 3`.
        """
        call: dict[str, Any] = {
            "step": step,
            "requested_model": MODEL,
            "prompt": prompt,
            "answers": [],
        }
        started = time.perf_counter()
        try:
            for _ in range(ATTEMPTS):
                response = self._complete(prompt, effort, max_tokens)
                # A response without choices counts as an invalid answer.
                choice = response.choices[0] if response.choices else None
                content = (choice.message.content if choice else None) or ""
                call["answers"].append(
                    {
                        "model": response.model,
                        "created": datetime.now(UTC).isoformat(timespec="seconds"),
                        # "length" tells a cut answer from bad JSON: gpt-oss counts its
                        # reasoning against max_tokens.
                        "finish_reason": choice.finish_reason if choice else None,
                        "usage": response.usage.model_dump() if response.usage else None,
                        "content": content,
                    }
                )
                parsed = parse_json(content)
                if parsed is not None and valid(parsed):
                    return parsed, call
            return None, call
        except openai.APIError as error:
            call["error"] = f"{type(error).__name__}: {error}"
            return None, call
        finally:
            call["seconds"] = round(time.perf_counter() - started, 1)

    def _complete(self, prompt: str, effort: Effort, max_tokens: int) -> Any:
        for wait in (*API_WAITS, None):
            try:
                return self._client.chat.completions.create(
                    model=MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=max_tokens,
                    reasoning_effort=effort,
                )
            except (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError):
                if wait is None:
                    raise
                time.sleep(wait)
        raise AssertionError("unreachable")
