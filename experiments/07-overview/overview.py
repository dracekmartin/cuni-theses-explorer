"""The overview of the prototype: the gates, the generation and the verification.

The steps follow the design of the overview in the application. The overview takes the
candidates of the search and chooses its citations first. Then the LLM writes with their
numbers, the verifier grades each sentence, and only supported sentences reach the answer.
A gate can stop the overview with a reason. The record of a run keeps every step and every
LLM call with its prompt and answers, so that a page can show how an overview came about.
A page shows the sentences of `answer` only. The texts of dropped chunks and of sentences
before the last safety check stay in the record for the maintainer.
"""

from __future__ import annotations

import os
import time
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
from typing import Any

from common import REPO_ROOT, run_name
from llm import LLM, fill_prompt, load_api_key
from passages import (
    RERANKER,
    Passage,
    Pool,
    Settings,
    choose_citations,
    describe_results,
    find_passages,
    format_passages,
    rerank,
)
from sentence_transformers import CrossEncoder

from explorer.db.connection import open_pool
from explorer.deployment import load_deployment
from explorer.domain import Language
from explorer.indexes.current import CurrentBuilds
from explorer.models.embedding import EncoderCache
from explorer.registrations import builtin_registry
from explorer.search.analysis import QUERY_LANGUAGES
from explorer.search.platform import PlatformWrapper
from explorer.search.setups import load_setup
from explorer.search.visibility import build_access_lookup

DEPLOYMENT = REPO_ROOT / "config" / "deployment" / "dev.toml"
SETUP = REPO_ROOT / "config" / "setups" / "bge-m3-dense.toml"
# The detected language of a query wins over the language of the UI when the dictionary of
# that language knows at least this share of its words. A guess for the prototype, not tuned.
# An overview needs the same share in the language of the answer.
CONFIDENT_LANGUAGE = 0.75
# e-INFRA allows 4 requests at once per key. A request that timed out at the client can
# still run on the server, so three leave it room.
LLM_WORKERS = 3
# The languages of the answer: those that the query analyzer tells apart.
LANGUAGE_NAMES = {Language.CS: "Czech", Language.EN: "English"}
# The rule of the prompt "generate" on the word for a thesis, by the language of the answer.
# On 2026-12-13 three of 8 Czech overviews called the theses "Thesis" or "Theses", the word
# of the English prompt, when the prompt asked only for "the word for a thesis" in Czech.
# With the Czech word, one still put "Theses" before the titles of theses. An example of
# a sentence that starts with a title removed it, but then every sentence started so.
THESIS_WORDS = {
    Language.CS: (
        'a thesis is "práce" or "závěrečná práce", in the plural "práce", never "thesis" or'
        ' "theses", also before the title of a thesis'
    ),
    Language.EN: 'a thesis is "thesis", in the plural "theses"',
}
# What the page shows instead of an overview when a gate stops it, in the language of the
# answer. The reason of the gate stays in the record of the run.
STOP_MESSAGES = {
    "evidence": {
        "cs": "V repozitáři k tomu není dost prací, přehled proto nevznikl.",
        "en": "The repository holds too little on this question, so there is no overview.",
    },
    "safety": {
        "cs": "Přehled k tomuto dotazu nevznikl kvůli ochraně osobních údajů a bezpečnosti.",
        "en": "There is no overview for this query, to protect personal data and safety.",
    },
    "support": {
        "cs": "Přehled se nepodařilo podložit citacemi, proto se nezobrazuje.",
        "en": "The overview could not be backed by citations, so it is not shown.",
    },
}


class Overview:
    """Answers queries with an overview over the database of the dev deployment."""

    def __init__(
        self,
        platform: PlatformWrapper,
        pool: Pool,
        reranker: CrossEncoder,
        llm: LLM,
        dspace_url: str,
        settings: Settings,
    ) -> None:
        self._platform = platform
        self._pool = pool
        self._reranker = reranker
        self._llm = llm
        self._dspace_url = dspace_url.rstrip("/")
        self._settings = settings

    def answer(self, query: str, ui_language: Language) -> dict[str, Any]:
        """Return the record of one overview, finished or stopped at a gate.

        `answer` holds the sentences to show, None when a gate stopped the overview.

        Raises:
            InvalidRequest: The query safety check of the search refuses the query, for
                example an empty one.
            ValueError: `ui_language` is neither Czech nor English.
        """
        if ui_language not in LANGUAGE_NAMES:
            raise ValueError(f"the overview answers in Czech or English, not in {ui_language}")
        created = datetime.now().astimezone()
        record: dict[str, Any] = {
            "name": run_name(query, created),
            "query": query,
            "created": created.isoformat(timespec="seconds"),
            "ui_language": ui_language.value,
            "answer_language": self._answer_language(query, ui_language).value,
            "settings": asdict(self._settings) | {"setup": SETUP.stem, "reranker": RERANKER},
            "timings": {},
            "gates": [],
            "llm_calls": [],
            "stopped": None,
            "sentences": [],
            "answer": None,
        }
        started = time.perf_counter()
        self._run(query, ui_language, record)
        record["timings"]["total"] = round(time.perf_counter() - started, 1)
        return record

    def _run(self, query: str, ui_language: Language, record: dict[str, Any]) -> None:
        timer = time.perf_counter()
        theses = self._platform.search(query, ui_language, 100).theses.candidates
        passages = find_passages(self._pool, theses, self._settings, self._dspace_url)
        record["results"] = describe_results(self._pool, theses[:10], self._dspace_url)
        record["timings"]["search"] = round(time.perf_counter() - timer, 1)
        timer = time.perf_counter()
        rerank(self._reranker, query, passages)
        record["timings"]["rerank"] = round(time.perf_counter() - timer, 1)
        chosen = choose_citations(passages, self._settings)
        record["candidates"] = [asdict(passage) | {"dropped": False} for passage in passages]
        timer = time.perf_counter()
        try:
            if len(chosen) < self._settings.min_chunks:
                reason = f"{len(chosen)} chunks reach the score {self._settings.min_chunk_score}"
                self._stop(record, "evidence", reason)
                return
            kept = self._check_input(query, chosen, record)
            if kept is not None:
                self._write(query, kept, record)
        finally:
            record["timings"]["llm"] = round(time.perf_counter() - timer, 1)

    def _answer_language(self, query: str, ui_language: Language) -> Language:
        detected, confidence = self._platform.setup.language_detector.detect(query, QUERY_LANGUAGES)
        if detected is not None and detected in LANGUAGE_NAMES and confidence >= CONFIDENT_LANGUAGE:
            return detected
        return ui_language

    def _check_input(
        self, query: str, chosen: list[Passage], record: dict[str, Any]
    ) -> list[Passage] | None:
        """Run the safety gate, then the gate of evidence on the chunks that it keeps.

        Return the kept chunks, or None when a gate stops the overview. The gate of evidence
        runs second, so that it never counts a chunk that the safety gate dropped.
        """
        safety, call = self._llm.ask_json(
            "safety of the input",
            fill_prompt("safety_input", query=query, passages=format_passages(chosen)),
            valid_safety,
        )
        record["llm_calls"].append(call)
        if safety is None or safety["question"] == "refuse":
            reason = safety.get("reason", "") if safety else "no valid answer from the LLM"
            self._stop(record, "safety", reason)
            return None
        dropped = set(safety.get("drop") or [])
        for candidate in record["candidates"]:
            candidate["dropped"] = candidate["number"] in dropped
        kept = [passage for passage in chosen if passage.number not in dropped]
        record["gates"].append(
            {
                "gate": "safety of the chunks",
                "passed": True,
                "reason": safety.get("reason", ""),
                "dropped": sorted(dropped),
            }
        )
        if len(kept) < self._settings.min_chunks:
            self._stop(record, "evidence", f"the safety gate left {len(kept)} chunks")
            return None
        enough, call = self._llm.ask_json(
            "sufficiency",
            fill_prompt("sufficiency", query=query, passages=format_passages(kept)),
            lambda answer: answer.get("answer") in ("yes", "partly", "no"),
        )
        record["llm_calls"].append(call)
        if enough is None or enough["answer"] == "no":
            self._stop(
                record, "evidence", enough.get("reason", "") if enough else "no valid answer"
            )
            return None
        record["gates"].append(
            {
                "gate": "evidence",
                "passed": True,
                "reason": f"{enough['answer']}: {enough.get('reason', '')}",
            }
        )
        return kept

    def _write(self, query: str, chosen: list[Passage], record: dict[str, Any]) -> None:
        by_number = {passage.number: passage for passage in chosen if passage.number is not None}
        answer_language = Language(record["answer_language"])
        language = LANGUAGE_NAMES[answer_language]
        prompt = fill_prompt(
            "generate",
            query=query,
            passages=format_passages(chosen),
            sentences=self._settings.sentences,
            language=language,
            thesis_words=THESIS_WORDS[answer_language],
        )
        written, call = self._llm.ask_json(
            "generate", prompt, valid_overview, effort="medium", max_tokens=4000
        )
        record["llm_calls"].append(call)
        if written is not None and self._drifted(written, record["answer_language"]):
            # On 2026-12-13 a Czech query over English passages got an English overview,
            # although the prompt asked for Czech. One more request names the mistake, and
            # the first overview stays when that request fails.
            prompt += (
                f"\n\nAn earlier answer to this prompt was not in {language}. Write every"
                f" sentence in {language}, also where the passages are in another language."
            )
            again, call = self._llm.ask_json(
                "generate again", prompt, valid_overview, effort="medium", max_tokens=4000
            )
            record["llm_calls"].append(call)
            written = again or written
        if written is None:
            self._stop(record, "support", "the LLM wrote no valid overview")
            return
        sentences = [
            {
                "text": sentence["text"].strip(),
                "citations": sorted({n for n in sentence["citations"] if n in by_number}),
                "llm_citations": sentence["citations"],
            }
            for sentence in written["sentences"]
        ]
        with ThreadPoolExecutor(LLM_WORKERS) as pool:
            verdicts = list(
                pool.map(
                    lambda item: self._verify(query, item[0], item[1], by_number),
                    enumerate(sentences, start=1),
                )
            )
        for sentence, (verdict, call) in zip(sentences, verdicts, strict=True):
            sentence |= verdict
            if call is not None:
                record["llm_calls"].append(call)
        record["sentences"] = sentences
        kept = [sentence for sentence in sentences if sentence["grade"] in ("full", "partial")]
        if len(kept) < self._settings.min_supported:
            self._stop(record, "support", f"{len(kept)} of {len(sentences)} sentences supported")
            return
        record["gates"].append(
            {
                "gate": "support",
                "passed": True,
                "reason": f"{len(kept)} of {len(sentences)} sentences supported",
            }
        )
        checked, call = self._llm.ask_json(
            "safety of the answer",
            fill_prompt("safety_answer", answer=" ".join(sentence["text"] for sentence in kept)),
            lambda answer: answer.get("answer") in ("allow", "refuse"),
        )
        record["llm_calls"].append(call)
        if checked is None or checked["answer"] == "refuse":
            self._stop(
                record, "safety", checked.get("reason", "") if checked else "no valid answer"
            )
            return
        record["gates"].append(
            {"gate": "safety of the answer", "passed": True, "reason": checked.get("reason", "")}
        )
        record["answer"] = kept

    def _drifted(self, written: dict[str, Any], expected: str) -> bool:
        """Tell whether the overview, or one of its sentences, is not in `expected`.

        On 2026-12-13 a Czech overview mixed English and Czech within its sentences. The
        whole text still came out Czech, with 0.64 of its words known to Czech, and one
        sentence came out English. Clean overviews had at least 0.86.
        """
        detector = self._platform.setup.language_detector
        texts = [sentence["text"] for sentence in written["sentences"]]
        detected, share = detector.detect(" ".join(texts), QUERY_LANGUAGES)
        if detected is None or detected.value != expected or share < CONFIDENT_LANGUAGE:
            return True
        return any(
            language is not None and language.value != expected
            for language, _ in (detector.detect(text, QUERY_LANGUAGES) for text in texts)
        )

    def _verify(
        self,
        query: str,
        number: int,
        sentence: dict[str, Any],
        by_number: dict[int, Passage],
    ) -> tuple[dict[str, str], dict[str, Any] | None]:
        # A sentence without a citation is unsupported, as in the TREC 2025 RAG track. So is
        # one that cites only chunks that were not chosen or that the safety gate dropped.
        if not sentence["citations"]:
            reason = "cites no chosen chunk" if sentence["llm_citations"] else "no citation"
            return {"grade": "none", "reason": reason}, None
        cited = [by_number[n] for n in sentence["citations"]]
        prompt = fill_prompt(
            "verify", query=query, sentence=sentence["text"], passages=format_passages(cited)
        )
        verdict, call = self._llm.ask_json(
            f"verify {number}",
            prompt,
            lambda answer: answer.get("grade") in ("full", "partial", "none"),
        )
        if verdict is None:
            return {"grade": "none", "reason": "no valid answer from the verifier"}, call
        return {"grade": verdict["grade"], "reason": verdict.get("reason", "")}, call

    def _stop(self, record: dict[str, Any], gate: str, reason: str) -> None:
        record["gates"].append({"gate": gate, "passed": False, "reason": reason})
        record["stopped"] = {
            "gate": gate,
            "message": STOP_MESSAGES[gate][record["answer_language"]],
        }


def _is_number(value: object) -> bool:
    # JSON true is an int in Python, and the LLM must not cite chunk 1 with it.
    return type(value) is int


def valid_overview(answer: dict[str, Any]) -> bool:
    """Tell whether the LLM returned sentences, each with a text and a list of numbers."""
    sentences = answer.get("sentences")
    return (
        isinstance(sentences, list)
        and bool(sentences)
        and all(
            isinstance(sentence, dict)
            and isinstance(sentence.get("text"), str)
            and isinstance(sentence.get("citations"), list)
            and all(_is_number(number) for number in sentence["citations"])
            for sentence in sentences
        )
    )


def valid_safety(answer: dict[str, Any]) -> bool:
    """Tell whether the safety check gave a verdict and, if any, a list of chunk numbers.

    Any other form of `drop` is invalid, so that a misread list never keeps a chunk that
    the LLM meant to drop.
    """
    drop = answer.get("drop", [])
    return (
        answer.get("question") in ("allow", "refuse")
        and isinstance(drop, list)
        and all(_is_number(number) for number in drop)
    )


@contextmanager
def open_overview(settings: Settings) -> Generator[Overview]:
    """Yield an `Overview` over the dev database, with the models on the CPU.

    The desktop has no CUDA, so the models compute on the CPU whatever the deployment says.
    """
    deployment = load_deployment(DEPLOYMENT, os.environ)
    registry = builtin_registry()
    with open_pool(deployment.config.database, deployment.secrets.database_password) as pool:
        builds = CurrentBuilds(pool, registry)
        setup = load_setup(SETUP, registry, builds, EncoderCache(registry, "cpu"))
        platform = PlatformWrapper(setup, build_access_lookup(pool))
        reranker = CrossEncoder(RERANKER, device="cpu", max_length=512)
        llm = LLM(load_api_key())
        yield Overview(platform, pool, reranker, llm, deployment.config.dspace.url, settings)
