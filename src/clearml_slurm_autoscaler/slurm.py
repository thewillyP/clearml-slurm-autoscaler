import shlex
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass

OVER = {
    "BOOT_FAIL",
    "CANCELLED",
    "COMPLETED",
    "DEADLINE",
    "FAILED",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "PREEMPTED",
    "REVOKED",
    "TIMEOUT",
}
IN_LINE = {"PENDING", "REQUEUED", "REQUEUE_FED", "REQUEUE_HOLD", "SPECIAL_EXIT"}
ANSWER_SECONDS = 120
SSH_FAILED = 255
PASSES = ("MaxSubmit", "Socket timed out", "Unable to contact slurm controller")


class SlurmError(Exception): ...


class TryAgain(SlurmError): ...


@dataclass(frozen=True)
class Job:
    number: str
    state: str
    name: str


@dataclass(frozen=True)
class Slurm:
    through: Sequence[str]


def ask(slurm: Slurm, command: Sequence[str], typed: str) -> str:
    try:
        answer = subprocess.run(
            [*slurm.through, shlex.join(command)],
            input=typed,
            capture_output=True,
            text=True,
            timeout=ANSWER_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as silence:
        raise TryAgain(f"{command[0]} did not answer within {ANSWER_SECONDS} seconds") from silence
    lost = answer.returncode == SSH_FAILED and f"{command[0]}: " not in answer.stderr
    if lost or any(words in answer.stderr for words in PASSES):
        raise TryAgain(answer.stderr.strip() or f"{command[0]} could not be reached")
    if answer.returncode != 0:
        raise SlurmError(answer.stderr.strip() or f"{command[0]} ended with exit code {answer.returncode}")
    return answer.stdout


def jobs_of(slurm: Slurm) -> list[Job]:
    lines = ask(
        slurm=slurm,
        command=["squeue", "--me", "--array", "--states=all", "--sort=i", "--noheader", "--format=%i|%T|%j"],
        typed="",
    ).splitlines()
    return [Job(*line.split("|", maxsplit=2)) for line in lines]


def longest_array(slurm: Slurm) -> int:
    lines = ask(slurm=slurm, command=["scontrol", "show", "config"], typed="").splitlines()
    settings = {name.strip(): value.strip() for name, _, value in (line.partition("=") for line in lines)}
    return int(settings["MaxArraySize"])


def submit(slurm: Slurm, script: str, options: Sequence[str], name: str, size: int) -> str:
    array = ",".join(str(index) for index in range(size))
    answer = ask(
        slurm=slurm,
        command=["sbatch", "--parsable", *options, f"--array={array}", f"--job-name={name}"],
        typed=script,
    )
    number, *_ = answer.strip().split(";")
    return number


def cancel(slurm: Slurm, jobs: Sequence[Job]) -> None:
    if jobs:
        ask(
            slurm=slurm,
            command=["scancel", "--quiet", *(job.number for job in jobs)],
            typed="",
        )
