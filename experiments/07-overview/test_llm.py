"""The prompt templates, the parsing of answers and the record of a call, without the API."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx2
import openai
from llm import LLM, fill_prompt, parse_json


def _response(content: str) -> Any:
    choice = SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")
    return SimpleNamespace(choices=[choice], model="gpt-oss-120b", usage=None)


def test_a_value_with_a_placeholder_is_not_filled_again() -> None:
    prompt = fill_prompt("verify", query="q", sentence="uses {passages}", passages="[1] text")
    assert "Sentence: uses {passages}" in prompt
    assert "Cited passages:\n[1] text" in prompt


def test_the_first_json_object_is_found_after_braces_in_prose() -> None:
    assert parse_json('Sure {see below}: {"answer": "yes"} {"answer": "no"}') == {"answer": "yes"}
    assert parse_json("no object here") is None


def test_every_answer_stays_in_the_record_until_one_is_valid() -> None:
    llm = LLM("key")
    answers = iter(["not json", '{"grade": "maybe"}', '{"grade": "full"}'])
    llm._complete = lambda *_: _response(next(answers))  # pyright: ignore[reportAttributeAccessIssue]
    parsed, call = llm.ask_json("verify 1", "prompt", lambda a: a.get("grade") == "full")
    assert parsed == {"grade": "full"}
    assert [answer["content"] for answer in call["answers"]] == [
        "not json",
        '{"grade": "maybe"}',
        '{"grade": "full"}',
    ]


def test_a_failed_api_gives_no_answer_and_an_error_in_the_record() -> None:
    def fail(*_: Any) -> Any:
        raise openai.APIConnectionError(request=httpx2.Request("POST", "https://llm.test/"))

    llm = LLM("key")
    llm._complete = fail  # pyright: ignore[reportAttributeAccessIssue]
    parsed, call = llm.ask_json("generate", "prompt", lambda _: True)
    assert parsed is None
    assert call["error"].startswith("APIConnectionError")
