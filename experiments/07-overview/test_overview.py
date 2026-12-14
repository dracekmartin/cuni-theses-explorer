"""The checks of the LLM answers and the order of the gates, with a scripted LLM."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from llm import PLACEHOLDER
from overview import Overview, valid_overview, valid_safety
from passages import Passage, Settings

from explorer.texts.languages import SimplemmaDetector


class ScriptedLLM:
    """Returns the given answers in order and remembers the steps and prompts that asked.

    None stands for an answer that failed its check.
    """

    def __init__(self, answers: list[dict[str, Any] | None]) -> None:
        self._answers = iter(answers)
        self.steps: list[str] = []
        self.prompts: list[str] = []

    def ask_json(
        self, step: str, prompt: str, *_: Any, **__: Any
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        self.steps.append(step)
        self.prompts.append(prompt)
        return next(self._answers), {"step": step}


def _overview(llm: ScriptedLLM) -> Overview:
    platform = SimpleNamespace(setup=SimpleNamespace(language_detector=SimplemmaDetector()))
    return Overview(platform, None, None, llm, "https://dspace.test", Settings())  # pyright: ignore[reportArgumentType]


def _passage(number: int) -> Passage:
    return Passage(number, "1", 1, "Title", 2020, None, "url", 0.5, "text", 0.9, number)


def _record(passages: list[Passage]) -> dict[str, Any]:
    candidates = [{"number": passage.number, "dropped": False} for passage in passages]
    return {"answer_language": "cs", "gates": [], "llm_calls": [], "candidates": candidates}


def test_a_json_true_is_no_chunk_number() -> None:
    assert not valid_overview({"sentences": [{"text": "A claim.", "citations": [True]}]})
    assert valid_overview({"sentences": [{"text": "A claim.", "citations": [1]}]})


def test_a_misread_list_of_dropped_chunks_is_invalid() -> None:
    assert not valid_safety({"question": "allow", "drop": "2, 3"})
    assert not valid_safety({"question": "allow", "drop": ["2"]})
    assert not valid_safety({"question": "allow", "drop": None})
    assert valid_safety({"question": "allow"})
    assert valid_safety({"question": "allow", "drop": [2]})


def test_the_gate_of_evidence_counts_only_the_chunks_that_safety_kept() -> None:
    llm = ScriptedLLM([{"question": "allow", "reason": "", "drop": [1, 2]}])
    chosen = [_passage(1), _passage(2), _passage(3)]
    record = _record(chosen)
    assert _overview(llm)._check_input("q", chosen, record) is None
    assert llm.steps == ["safety of the input"]
    assert record["stopped"]["gate"] == "evidence"
    assert [candidate["dropped"] for candidate in record["candidates"]] == [True, True, False]


def test_a_refused_query_stops_before_the_gate_of_evidence() -> None:
    llm = ScriptedLLM([{"question": "refuse", "reason": "a private person", "drop": []}])
    chosen = [_passage(1), _passage(2)]
    record = _record(chosen)
    assert _overview(llm)._check_input("q", chosen, record) is None
    assert llm.steps == ["safety of the input"]
    assert record["stopped"]["gate"] == "safety"


def test_one_english_sentence_in_a_czech_overview_counts_as_another_language() -> None:
    czech = [
        "Práce zkoumají, jak studenti zvládají stres ve zkouškovém období.",
        "Autoři popisují, co studentům pomáhá a co jim naopak škodí.",
        "Většina studentů se podle nich učí plánovat čas a odpočívat.",
    ]
    english = "The theses also find that students who sleep well cope better with the exams."
    overview = _overview(ScriptedLLM([]))

    def written(texts: list[str]) -> dict[str, Any]:
        return {"sentences": [{"text": text, "citations": [1]} for text in texts]}

    assert not overview._drifted(written(czech), "cs")
    assert overview._drifted(written([*czech, english]), "cs")


def test_the_prompt_of_a_czech_overview_gives_the_czech_word_for_a_thesis() -> None:
    llm = ScriptedLLM([None])
    record = _record([])
    _overview(llm)._write("q", [_passage(1), _passage(2)], record)
    assert llm.steps == ["generate"]
    assert 'a thesis is "práce"' in llm.prompts[0]
    assert not PLACEHOLDER.search(llm.prompts[0])
    assert record["stopped"]["gate"] == "support"


def test_a_sentence_that_cites_only_unchosen_chunks_is_unsupported_without_a_call() -> None:
    sentence = {"text": "A claim.", "citations": [], "llm_citations": [9]}
    verdict, call = _overview(ScriptedLLM([]))._verify("q", 1, sentence, {})
    assert verdict == {"grade": "none", "reason": "cites no chosen chunk"}
    assert call is None
