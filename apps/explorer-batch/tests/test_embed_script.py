import os
import shutil
import signal
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path

import pytest

_REPOSITORY = Path(__file__).resolve().parents[3]
_SCRIPT = _REPOSITORY / "apps" / "explorer-batch" / "slurm" / "embed.sbatch"

# Stands in for `explorer-batch embed run`: notes its arguments, then exits with the code in
# FAKE_MODE. With `term` it exits with 75 shortly after SIGTERM, with `killed` it kills
# itself with SIGKILL on SIGTERM.
_FAKE_COMMAND = """#!/bin/bash
echo "$@" > "$FAKE_LOG/command"
case "$FAKE_MODE" in
  term|killed)
    if [ "$FAKE_MODE" = term ]; then trap 'sleep 0.2; exit 75' TERM; fi
    if [ "$FAKE_MODE" = killed ]; then trap 'kill -KILL $$' TERM; fi
    touch "$FAKE_LOG/started"
    while true; do sleep 0.1; done ;;
  *) exit "$FAKE_MODE" ;;
esac
"""
_FAKE_SCONTROL = """#!/bin/bash
echo "$@" >> "$FAKE_LOG/scontrol"
"""


def _environment(tmp_path: Path, mode: str, restarts: int = 0) -> dict[str, str]:
    bin_folder = tmp_path / "bin"
    bin_folder.mkdir()
    for name, content in (("explorer-batch", _FAKE_COMMAND), ("scontrol", _FAKE_SCONTROL)):
        (bin_folder / name).write_text(content, encoding="utf-8", newline="\n")
        (bin_folder / name).chmod(0o755)
    return {
        **os.environ,
        "PATH": f"{bin_folder}{os.pathsep}{os.environ['PATH']}",
        # env.sh puts the folders of /work/$USER/explorer first in PATH, which must not hold
        # the real program.
        "USER": "fake-user-without-work",
        "SLURM_SUBMIT_DIR": str(_REPOSITORY),
        "SLURM_JOB_ID": "99",
        "SLURM_RESTART_COUNT": str(restarts),
        "FAKE_MODE": mode,
        "FAKE_LOG": str(tmp_path),
    }


def _start(
    environment: dict[str, str], shards: Sequence[str] = ("0-4",)
) -> subprocess.Popen[bytes]:
    bash = shutil.which("bash")
    assert bash is not None
    command = [bash, str(_SCRIPT), "/work/fake/runs/fake-run", *shards]
    # The job script of this repository with arguments of the test, no input of a user. Its
    # own session, so that a test can signal it with the command like SLURM does.
    return subprocess.Popen(  # noqa: S603
        command,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )


def _wait_until_started(tmp_path: Path) -> None:
    deadline = time.monotonic() + 20
    while not (tmp_path / "started").exists() and time.monotonic() < deadline:
        time.sleep(0.05)


def _requeues(tmp_path: Path) -> list[str]:
    path = tmp_path / "scontrol"
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


def _finish(process: subprocess.Popen[bytes]) -> int:
    process.communicate(timeout=30)
    return process.returncode


def test_job_script_asks_for_the_account_the_warning_the_requeue_and_one_gpu() -> None:
    options = {
        line.removeprefix("#SBATCH ").strip()
        for line in _SCRIPT.read_text(encoding="utf-8").splitlines()
        if line.startswith("#SBATCH ")
    }
    assert {
        "--account=ksiprj",
        "--gres=gpu:L40:1",
        "--signal=B:USR1@120",
        "--requeue",
        "--open-mode=append",
    } <= options


@pytest.mark.linux
def test_finished_command_ends_the_job_without_a_requeue(tmp_path: Path) -> None:
    assert _finish(_start(_environment(tmp_path, "0"))) == 0
    assert (tmp_path / "command").read_text(encoding="utf-8").split() == [
        "embed",
        "run",
        "/work/fake/runs/fake-run",
        "--device",
        "cuda",
        "--shards",
        "0-4",
    ]
    assert _requeues(tmp_path) == []


def _array_task(environment: dict[str, str], task: int, tasks: range) -> dict[str, str]:
    """The environment of task `task` of the array `tasks`, as SLURM sets it."""
    return {
        **environment,
        "SLURM_ARRAY_JOB_ID": "98",
        "SLURM_ARRAY_TASK_ID": str(task),
        "SLURM_ARRAY_TASK_MIN": str(tasks.start),
        "SLURM_ARRAY_TASK_MAX": str(tasks[-1]),
        "SLURM_ARRAY_TASK_STEP": str(tasks.step),
        "SLURM_ARRAY_TASK_COUNT": str(len(tasks)),
    }


# Task 3 of the whole array, and task 3 submitted again alone after it failed.
@pytest.mark.linux
@pytest.mark.parametrize("tasks", [range(1, 5), range(3, 4)])
def test_task_of_a_job_array_embeds_the_part_with_its_number(tmp_path: Path, tasks: range) -> None:
    environment = _array_task(_environment(tmp_path, "0"), 3, tasks)
    assert _finish(_start(environment, shards=("4",))) == 0
    command = (tmp_path / "command").read_text(encoding="utf-8").split()
    assert command[-2:] == ["--part", "3/4"]


@pytest.mark.linux
def test_job_array_without_the_number_of_parts_ends_without_the_command(
    tmp_path: Path,
) -> None:
    environment = _array_task(_environment(tmp_path, "0"), 1, range(1, 5))
    assert _finish(_start(environment, shards=())) == 2
    assert not (tmp_path / "command").exists()
    assert _requeues(tmp_path) == []


@pytest.mark.linux
@pytest.mark.parametrize("restarts", [0, 2])
def test_command_that_exits_with_75_returns_the_job_to_the_queue(
    tmp_path: Path, restarts: int
) -> None:
    assert _finish(_start(_environment(tmp_path, "75", restarts))) == 75
    assert _requeues(tmp_path) == ["requeue 99"]


@pytest.mark.linux
def test_job_returned_three_times_stays_out_of_the_queue(tmp_path: Path) -> None:
    assert _finish(_start(_environment(tmp_path, "75", restarts=3))) == 75
    assert _requeues(tmp_path) == []


@pytest.mark.linux
@pytest.mark.parametrize("mode", ["1", "2", "78", "137"])
def test_failure_without_the_warning_is_left_to_a_person(tmp_path: Path, mode: str) -> None:
    assert _finish(_start(_environment(tmp_path, mode))) == int(mode)
    assert _requeues(tmp_path) == []


@pytest.mark.linux
def test_warning_before_the_time_limit_stops_the_command_and_returns_the_job_to_the_queue(
    tmp_path: Path,
) -> None:
    process = _start(_environment(tmp_path, "term"))
    _wait_until_started(tmp_path)
    # SLURM sends the signal of --signal=B:... only to the shell of the job script.
    process.send_signal(signal.SIGUSR1)
    assert _finish(process) == 75
    assert _requeues(tmp_path) == ["requeue 99"]


@pytest.mark.linux
def test_command_killed_after_the_warning_returns_the_job_to_the_queue(tmp_path: Path) -> None:
    process = _start(_environment(tmp_path, "killed"))
    _wait_until_started(tmp_path)
    process.send_signal(signal.SIGUSR1)
    assert _finish(process) == 128 + signal.SIGKILL
    assert _requeues(tmp_path) == ["requeue 99"]


@pytest.mark.linux
def test_scancel_ends_the_job_without_a_requeue(tmp_path: Path) -> None:
    process = _start(_environment(tmp_path, "term"))
    _wait_until_started(tmp_path)
    # scancel sends SIGTERM to every process of the job, the shell included.
    os.killpg(process.pid, signal.SIGTERM)
    assert _finish(process) == -signal.SIGTERM
    time.sleep(0.5)
    assert _requeues(tmp_path) == []
