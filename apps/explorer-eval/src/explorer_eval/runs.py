"""A run of one setup over the queries of an evaluation set, and the files that it writes.

The run searches each query of `eval/<version>/queries.jsonl` through `PlatformWrapper`, as
the API does, and keeps at most 100 theses per query. It writes a TREC run and a results
file in the formats of `eval/README.md`, both with the version in their path. Until the last
query, each answered query is one line of a progress file next to the TREC run, so a stopped
run continues with the next query. The first line of the progress file holds the fingerprint
of the setup and a digest of the queries. A run that finds other values there, or cannot
read the file, starts again, so a TREC run never mixes two index builds. Once the TREC run
and the results file are written, the run deletes the progress file.
"""

import hashlib
import json
import logging
import math
import os
import re
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self, cast

from pydantic import BaseModel, ConfigDict, ValidationError

from explorer.domain import ConfigurationError, InvalidRequest
from explorer.search.platform import MAX_LIMIT, PlatformWrapper

# The folder of the runs in `data/runs/`, and the value of `experiment` in the results file.
EXPERIMENT = "explorer-eval"

_logger = logging.getLogger(__name__)
# A version, such as `v1`, or a part of a version, such as `v2/dev`.
_VERSION = re.compile(r"v\d+(/[a-z]+)?")


@dataclass(frozen=True, slots=True)
class EvalQuery:
    """A query of the evaluation set, with the id that its judgments in `qrels.txt` use."""

    query_id: str
    text: str


@dataclass(frozen=True, slots=True)
class RunFiles:
    """The files of a run of one setup over one version of the evaluation set."""

    queries: Path
    progress: Path
    run: Path
    results: Path
    # The path of `run` from the root of the repository, with slashes, as the results file
    # gives it to `eval/score.py`.
    run_name: str

    @classmethod
    def for_setup(cls, root: Path, version: str, setup: str) -> Self:
        """Return the files of the run of `setup` over `version` in the repository `root`.

        For example, version `v2/dev` and setup `bge-m3-dense` give the queries
        `eval/v2/dev/queries.jsonl`, the TREC run
        `data/runs/explorer-eval/v2/dev/bge-m3-dense.run` with the progress file
        `bge-m3-dense.progress.jsonl` in the same folder, and the results file
        `results/v2/dev/bge-m3-dense.json`.

        Raises:
            ConfigurationError: `version` is neither a version such as `v1` nor a part of
                a version such as `v2/dev`.
        """
        if not _VERSION.fullmatch(version):
            raise ConfigurationError(f"{version!r} is not a version of the evaluation set")
        run_name = f"data/runs/{EXPERIMENT}/{version}/{setup}.run"
        run = root / run_name
        return cls(
            queries=root / "eval" / version / "queries.jsonl",
            progress=run.with_name(f"{setup}.progress.jsonl"),
            run=run,
            results=root / "results" / version / f"{setup}.json",
            run_name=run_name,
        )


def read_queries(path: Path) -> tuple[EvalQuery, ...]:
    """Return the queries of a file `queries.jsonl`, in the order of its lines.

    Only the fields `id` and `text` are read, and empty lines count for nothing.

    Raises:
        ConfigurationError: The file cannot be read or holds no query, a line is not a JSON
            object with the strings `id` and `text`, or an id comes twice.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as err:
        raise ConfigurationError(f"{path}: cannot read the queries ({err.strerror})") from err
    except UnicodeDecodeError as err:
        raise ConfigurationError(f"{path}: the queries are not in UTF-8") from err
    queries: dict[str, EvalQuery] = {}
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        query = _parse_query(line)
        if query is None:
            raise ConfigurationError(f"{path}:{number}: not an object with the strings id and text")
        if query.query_id in queries:
            raise ConfigurationError(f"{path}:{number}: the id {query.query_id!r} comes twice")
        queries[query.query_id] = query
    if not queries:
        raise ConfigurationError(f"{path}: no query")
    return tuple(queries.values())


def evaluate_setup(
    platform: PlatformWrapper,
    queries: Sequence[EvalQuery],
    files: RunFiles,
    stop: Callable[[], bool],
) -> bool:
    """Search each query that the progress file lacks, and write the run after the last one.

    Return True when the TREC run and the results file are written. Return False when `stop`
    returned True before the last query: the progress file then holds every query answered
    so far, and the next call with the same setup and queries continues with the next one.
    A query that the query safety check refuses has no theses in the TREC run, and the
    results file lists it under `refused_queries`.
    """
    setup = platform.setup
    header = _ProgressHeader(fingerprint=setup.fingerprint, queries=_digest(queries))
    stored = _restore_progress(files.progress, header)
    answers = stored or {}
    files.progress.parent.mkdir(parents=True, exist_ok=True)
    with files.progress.open("w" if stored is None else "a", encoding="utf-8") as progress:
        if stored is None:
            progress.write(header.model_dump_json() + "\n")
        for query in queries:
            if query.query_id in answers:
                continue
            if stop():
                return False
            answer = _search(platform, query)
            progress.write(answer.model_dump_json() + "\n")
            # A killed process loses only the query in progress, not answers in the buffer.
            progress.flush()
            answers[query.query_id] = answer
    ordered = [answers[query.query_id] for query in queries]
    _write_file(files.run, _format_run(setup.name, ordered))
    _write_file(files.results, _format_results(platform, files.run_name, ordered))
    files.progress.unlink()
    return True


class _ProgressHeader(BaseModel):
    model_config = ConfigDict(frozen=True)

    fingerprint: str
    # The digest of the ids and texts of the queries.
    queries: str


class _ProgressLine(BaseModel):
    model_config = ConfigDict(frozen=True)

    query: str
    # True when the query safety check refused the query, which then has no theses.
    refused: bool
    seconds: float
    # The seconds of each stage in the trace of the search, in the order of the trace.
    stages: dict[str, float]
    # The id and score of each thesis, the best first.
    theses: tuple[tuple[str, float], ...]


def _parse_query(line: str) -> EvalQuery | None:
    try:
        content: object = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(content, dict):
        return None
    # The keys of a JSON object are always strings.
    fields = cast("dict[str, object]", content)
    query_id, text = fields.get("id"), fields.get("text")
    if not isinstance(query_id, str) or not isinstance(text, str):
        return None
    return EvalQuery(query_id, text)


def _digest(queries: Sequence[EvalQuery]) -> str:
    content = json.dumps([[query.query_id, query.text] for query in queries], ensure_ascii=False)
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def _restore_progress(path: Path, header: _ProgressHeader) -> dict[str, _ProgressLine] | None:
    """Return the answers of a stopped run, or None when the run has to start again.

    A process killed while it wrote a line leaves the line without its line break. Such
    a line is cut off the file, so its query is searched again and the next answer starts
    on a line of its own.
    """
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        return None
    complete = content.rfind(b"\n") + 1
    if complete < len(content):
        with path.open("r+b") as file:
            file.truncate(complete)
    lines = content[:complete].splitlines()
    if not lines:
        return None
    try:
        stored = _ProgressHeader.model_validate_json(lines[0])
        answers = [_ProgressLine.model_validate_json(line) for line in lines[1:]]
    except ValidationError:
        _logger.warning("%s cannot be read, the run starts again", path)
        return None
    if stored != header:
        _logger.warning("%s holds another setup or other queries, the run starts again", path)
        return None
    return {answer.query: answer for answer in answers}


def _search(platform: PlatformWrapper, query: EvalQuery) -> _ProgressLine:
    started = time.perf_counter()
    try:
        # The evaluation set has no language of a user interface, so the query goes without
        # one, as from a client that sends none.
        result = platform.search(query.text, None, MAX_LIMIT)
    except InvalidRequest:
        seconds = time.perf_counter() - started
        return _ProgressLine(
            query=query.query_id, refused=True, seconds=seconds, stages={}, theses=()
        )
    seconds = time.perf_counter() - started
    return _ProgressLine(
        query=query.query_id,
        refused=False,
        seconds=seconds,
        stages={entry.stage: entry.seconds for entry in result.trace},
        theses=tuple((thesis.thesis_id, thesis.score) for thesis in result.theses.candidates),
    )


def _format_run(setup: str, answers: Sequence[_ProgressLine]) -> str:
    lines = [
        f"{answer.query} Q0 {thesis} {rank} {score:.6f} {setup}\n"
        for answer in answers
        for rank, (thesis, score) in enumerate(answer.theses, start=1)
    ]
    return "".join(lines)


def _format_results(
    platform: PlatformWrapper, run_name: str, answers: Sequence[_ProgressLine]
) -> str:
    setup = platform.setup
    indexes = {
        name: {"build": index.index_build.build_id, "snapshot": index.index_build.snapshot}
        for name, index in setup.searcher.indexes.items()
    }
    searched = [answer for answer in answers if not answer.refused]
    results = {
        "experiment": EXPERIMENT,
        "setup": setup.name,
        "run": run_name,
        "fingerprint": setup.fingerprint,
        "pipeline": {**setup.searcher.settings, "indexes": indexes},
        "cost": _measure_time(searched),
        "refused_queries": [answer.query for answer in answers if answer.refused],
    }
    return json.dumps(results, indent=2, ensure_ascii=False) + "\n"


def _measure_time(searched: Sequence[_ProgressLine]) -> Mapping[str, object]:
    seconds = sorted(answer.seconds for answer in searched)
    stages = searched[0].stages if searched else {}
    return {
        "query_ms_median": _milliseconds(statistics.median(seconds)) if seconds else None,
        # The nearest rank, so the value is the time of a query that really ran.
        "query_ms_p95": _milliseconds(seconds[math.ceil(0.95 * len(seconds)) - 1])
        if seconds
        else None,
        "stage_ms_median": {
            stage: _milliseconds(statistics.median(answer.stages[stage] for answer in searched))
            for stage in stages
        },
    }


def _milliseconds(seconds: float) -> float:
    return round(seconds * 1000, 1)


def _write_file(path: Path, text: str) -> None:
    # Written under another name and then renamed, so a file under its final name is always
    # whole. LF on every system, so a run has the same bytes on Windows and Linux.
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as file:
        file.write(text)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)
