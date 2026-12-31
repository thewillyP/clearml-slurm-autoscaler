import json
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from typing import Any, cast

import pytest
from clearml.backend_api.session.callresult import CallResult
from clearml.backend_api.session.client import APIClient, APIError

from clearml_slurm_autoscaler.autoscaler import Autoscaler, place_for, step
from clearml_slurm_autoscaler.slurm import Slurm, SlurmError

SCRIPT = """#!/bin/bash
#SBATCH --mem=1G

# what follows runs
echo "$TASK_ID|$TASK_IMAGE|$SECRET|$PASSED|$CLEARML_WORKER_ID"
"""
LONG_LINE = [f"task{number:03}" for number in range(250)]


def refused() -> APIError:
    meta = SimpleNamespace(result_code=400, result_subcode=1, result_msg="refused")
    return APIError(cast(CallResult, SimpleNamespace(response_data={}, meta=meta)))


class Server:
    def __init__(self) -> None:
        self.entries: dict[str, list[str]] = {}
        self.known: dict[str, SimpleNamespace] = {}
        self.said: list[str] = []
        self.queues = self
        self.tasks = SimpleNamespace(get_all=self.get_tasks, failed=self.failed, enqueue=self.enqueue)
        self.session = self
        self.lock = Lock()

    def get_all(self, name: str, only_fields: list[str]) -> list[SimpleNamespace]:
        wanted = name.strip("^$").replace("\\", "")
        return [SimpleNamespace(id=queue) for queue in self.entries if queue == wanted]

    def create(self, name: str) -> SimpleNamespace:
        self.entries[name] = []
        return SimpleNamespace(id=name)

    def get_by_id(self, queue: str) -> SimpleNamespace:
        return SimpleNamespace(entries=[SimpleNamespace(task=task) for task in self.entries[queue]])

    def add_task(self, queue: str, task: str) -> None:
        with self.lock:
            if task in self.entries[queue]:
                raise refused()
            self.entries[queue].append(task)
            self.change(task=task, execution=SimpleNamespace(queue=queue))

    def remove_task(self, queue: str, task: str) -> SimpleNamespace:
        with self.lock:
            if task not in self.entries[queue]:
                raise refused()
            self.entries[queue].remove(task)
        return SimpleNamespace(removed=1)

    def move_task_to_front(self, queue: str, task: str) -> None:
        with self.lock:
            self.entries[queue].sort(key=lambda entry: entry != task)

    def get_tasks(self, **query: Any) -> list[SimpleNamespace]:
        if "id" in query:
            return [self.known[id] for id in query["id"] if id in self.known]
        return [task for task in self.known.values() if task.status in query["status"]] if query["page"] == 0 else []

    def failed(self, task: str, status_reason: str, status_message: str, force: bool) -> None:
        self.change(task=task, status="failed", status_reason=status_reason)

    def enqueue(self, task: str, queue: str) -> None:
        self.change(task=task, status="queued", status_reason="", execution=SimpleNamespace(queue=queue))
        for entries in self.entries.values():
            if task in entries:
                entries.remove(task)
        self.entries[queue].append(task)

    def send_request(self, service: str, action: str, data: bytes, headers: Mapping[str, str]) -> None:
        self.said.append(json.loads(data)["msg"])

    def change(self, task: str, **fields: Any) -> None:
        self.known[task].__dict__.update(fields)

    def make(self, task: str, options: str) -> None:
        self.known[task] = SimpleNamespace(
            id=task,
            status="created",
            status_reason="",
            status_changed=datetime.now(UTC),
            last_worker=None,
            execution=None,
            container={"image": "some/image:1"},
            hyperparams={"slurm": {"options": SimpleNamespace(value=options)}},
        )
        self.enqueue(task=task, queue="gpu")


@dataclass(frozen=True)
class World:
    server: Server
    folder: Path
    autoscaler: Autoscaler

    def slurm(self) -> dict[str, Any]:
        return json.loads((self.folder / "state.json").read_text())

    def set_slurm(self, **fields: Any) -> None:
        (self.folder / "state.json").write_text(json.dumps({**self.slurm(), **fields}))

    def set_job(self, state: str) -> None:
        self.set_slurm(jobs=[{**job, "state": state} for job in self.slurm()["jobs"]])

    def jobs(self) -> list[tuple[str, str]]:
        return [(self.task_of(job), job["state"]) for job in self.slurm()["jobs"]]

    def task_of(self, job: dict[str, Any]) -> str:
        done = subprocess.run(
            ["bash"],
            input=job["script"],
            env=dict(zip(("SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID"), job["number"].split("_"), strict=True)),
            capture_output=True,
            text=True,
            check=True,
        )
        task, *_ = done.stdout.split("|")
        return task

    def look(self) -> None:
        step(self.autoscaler)


@pytest.fixture
def world(tmp_path: Path) -> World:
    calm = {
        "jobs": [],
        "requests": 0,
        "longest_array": 100,
        "away": False,
        "goes_away": False,
        "refusal": None,
        "exit_code": 1,
        "submits_anyway": False,
    }
    (tmp_path / "state.json").write_text(json.dumps(calm))
    (tmp_path / "arrays").mkdir()
    server = Server()
    clearml = cast(APIClient, server)
    return World(
        server=server,
        folder=tmp_path,
        autoscaler=Autoscaler(
            clearml=clearml,
            slurm=Slurm(through=[sys.executable, str(Path(__file__).with_name("slurm_stand_in.py")), str(tmp_path)]),
            arrays=tmp_path / "arrays",
            places=[place_for(clearml=clearml, queue="gpu", script=SCRIPT)],
            max_jobs=2,
            passed={"SECRET": "it's a $secret"},
            stopping=lambda: False,
        ),
    )


def test_a_task_becomes_one_job_with_its_own_options(world: World) -> None:
    world.server.make(task="a", options="--mem=64G --comment='two words'")
    world.look()
    world.look()
    (job,) = world.slurm()["jobs"]
    assert world.jobs() == [("a", "PENDING")]
    assert job["options"] == ["--mem=64G", "--comment=two words"]
    assert world.server.entries == {"gpu": [], "gpu-in-slurm": ["a"]}
    assert world.server.said == ["Handed to Slurm as job 1_0"]


def test_the_script_gets_the_task_and_the_passed_variables(world: World) -> None:
    world.server.make(task="a", options="")
    world.look()
    (job,) = world.slurm()["jobs"]
    assert job["script"].startswith("#!/bin/bash\n#SBATCH --mem=1G\n")
    done = subprocess.run(
        ["bash"],
        input=job["script"],
        env={"SLURM_ARRAY_JOB_ID": "7", "SLURM_ARRAY_TASK_ID": "0"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout == "a|some/image:1|it's a $secret|SECRET CLEARML_WORKER_ID|gpu:7_0\n"


def test_the_job_limit_takes_the_first_in_line(world: World) -> None:
    for task in ("a", "b", "c"):
        world.server.make(task=task, options="")
    world.look()
    assert world.jobs() == [("a", "PENDING"), ("b", "PENDING")]
    assert world.server.entries["gpu"] == ["c"]


def test_a_long_line_takes_few_requests_and_keeps_its_order(world: World) -> None:
    for task in LONG_LINE:
        world.server.make(task=task, options="--mem=2G")
    roomy = replace(world.autoscaler, max_jobs=1000)
    step(roomy)
    step(roomy)
    assert world.jobs() == [(task, "PENDING") for task in LONG_LINE]
    assert world.slurm()["requests"] == 3
    assert world.server.entries["gpu"] == []
    assert sorted(world.server.entries["gpu-in-slurm"]) == LONG_LINE


def test_other_options_mean_another_request_but_the_same_order(world: World) -> None:
    line = [("a", "--mem=1G"), ("b", "--mem=1G"), ("c", "--mem=2G"), ("d", "--mem=1G")]
    for task, options in line:
        world.server.make(task=task, options=options)
    step(replace(world.autoscaler, max_jobs=1000))
    jobs = world.slurm()["jobs"]
    assert [(world.task_of(job), *job["options"]) for job in jobs] == line
    assert world.slurm()["requests"] == 3


def test_aborting_one_task_leaves_the_others_of_its_request(world: World) -> None:
    for task in ("a", "b"):
        world.server.make(task=task, options="")
    world.look()
    world.server.change(task="a", status="stopped", status_reason="")
    world.look()
    world.look()
    assert world.jobs() == [("a", "CANCELLED"), ("b", "PENDING")]
    assert world.server.entries == {"gpu": [], "gpu-in-slurm": ["b"]}


def test_trouble_with_one_task_does_not_hold_up_the_others(world: World) -> None:
    for task in ("a", "b"):
        world.server.make(task=task, options="")
    add_task = world.server.add_task

    def lose_a(queue: str, task: str) -> None:
        if task == "a":
            raise ConnectionError("lost")
        add_task(queue=queue, task=task)

    world.server.add_task = lose_a
    with pytest.raises(ConnectionError):
        world.look()
    world.server.add_task = add_task
    world.look()
    assert world.jobs() == [("b", "PENDING"), ("a", "PENDING")]
    assert {task.status for task in world.server.known.values()} == {"queued"}


@pytest.mark.parametrize(
    ("options", "refusal", "reason"),
    [
        ("--mem=lots", "sbatch: error: Invalid --mem", "Slurm refused the job: sbatch: error: Invalid --mem"),
        ("--comment='x", None, "Cannot read slurm/options: No closing quotation"),
    ],
)
def test_bad_options_fail_the_task(world: World, options: str, refusal: str | None, reason: str) -> None:
    world.set_slurm(refusal=refusal, exit_code=255)
    world.server.make(task="a", options=options)
    world.look()
    assert world.server.known["a"].status == "failed"
    assert world.server.known["a"].status_reason == reason
    assert world.server.entries == {"gpu": [], "gpu-in-slurm": []}


@pytest.mark.parametrize(
    "trouble",
    [
        {"refusal": "Unable to contact slurm controller", "goes_away": True},
        {"refusal": "QOSMaxSubmitJobPerUserLimit"},
        {"refusal": "Socket timed out on send/recv operation"},
        {"refusal": "Connection to some-host closed by remote host.", "exit_code": 255},
    ],
)
def test_the_task_goes_back_when_slurm_takes_nothing(world: World, trouble: dict[str, Any]) -> None:
    world.set_slurm(**trouble)
    for task in ("a", "b"):
        world.server.make(task=task, options="")
    with pytest.raises(SlurmError):
        world.look()
    assert world.server.entries["gpu"] == ["a", "b"]
    assert world.server.entries["gpu-in-slurm"] == []
    assert world.server.known["a"].status == "queued"


def test_a_late_answer_does_not_submit_twice(world: World) -> None:
    world.set_slurm(refusal="Socket timed out on send/recv operation", submits_anyway=True)
    world.server.make(task="a", options="")
    world.look()
    world.look()
    assert world.jobs() == [("a", "PENDING")]
    assert world.server.known["a"].status == "queued"


def test_a_job_that_ends_before_the_task_starts_fails_the_task(world: World) -> None:
    world.server.make(task="a", options="")
    world.look()
    world.set_job(state="NODE_FAIL")
    world.look()
    assert world.server.known["a"].status_reason == "Slurm job 1_0 ended: NODE_FAIL"
    assert world.server.entries == {"gpu": [], "gpu-in-slurm": []}


def test_cancelling_a_whole_request_in_slurm_fails_its_tasks(world: World) -> None:
    for task in ("a", "b"):
        world.server.make(task=task, options="")
    world.look()
    first, _ = world.slurm()["jobs"]
    world.set_slurm(jobs=[{**first, "number": "1", "state": "CANCELLED"}])
    world.look()
    assert {task.status_reason for task in world.server.known.values()} == {"Slurm job 1 ended: CANCELLED"}
    assert world.server.entries == {"gpu": [], "gpu-in-slurm": []}


@pytest.mark.parametrize(
    ("status", "reason"),
    [("in_progress", ""), ("stopped", "user abort")],
)
def test_a_job_killed_while_running_fails_the_task(world: World, status: str, reason: str) -> None:
    world.server.make(task="a", options="")
    world.look()
    world.server.remove_task(queue="gpu-in-slurm", task="a")
    long_ago = datetime.now(UTC) - timedelta(minutes=2)
    world.server.change(task="a", status=status, status_reason=reason, status_changed=long_ago, last_worker="gpu:1_0")
    world.set_job(state="TIMEOUT")
    world.look()
    assert world.server.known["a"].status_reason == "Slurm job 1_0 ended: TIMEOUT"


def test_a_preempted_job_goes_on(world: World) -> None:
    world.server.make(task="a", options="")
    world.look()
    world.server.remove_task(queue="gpu-in-slurm", task="a")
    world.server.change(task="a", status="stopped", status_reason="user abort", last_worker="gpu:1_0")
    world.look()
    world.look()
    assert world.jobs() == [("a", "PENDING")]
    assert world.server.known["a"].status == "queued"
    assert world.server.entries == {"gpu": [], "gpu-in-slurm": ["a"]}


@pytest.mark.parametrize("aborted", [True, False])
def test_an_aborted_or_deleted_task_frees_its_place_in_line(world: World, aborted: bool) -> None:
    world.server.make(task="a", options="")
    world.look()
    if aborted:
        world.server.change(task="a", status="stopped", status_reason="")
    else:
        del world.server.known["a"]
    world.look()
    world.look()
    assert world.jobs() == [("a", "CANCELLED")]
    assert world.server.entries == {"gpu": [], "gpu-in-slurm": []}


@pytest.mark.parametrize("last_seen", ["PENDING", "RUNNING"])
def test_a_task_that_starts_keeps_its_job(world: World, last_seen: str) -> None:
    world.server.make(task="a", options="")
    world.look()
    world.set_job(state=last_seen)
    world.server.remove_task(queue="gpu-in-slurm", task="a")
    world.look()
    assert world.jobs() == [("a", last_seen)]


@pytest.mark.parametrize("state", ["PENDING", "RUNNING"])
def test_a_task_queued_again_gets_a_new_job(world: World, state: str) -> None:
    world.server.make(task="a", options="--mem=1G")
    world.look()
    world.set_job(state=state)
    world.server.make(task="a", options="--mem=2G")
    world.look()
    world.look()
    assert world.jobs() == [("a", "CANCELLED"), ("a", "PENDING")]
    assert world.slurm()["jobs"][-1]["options"] == ["--mem=2G"]


def test_other_jobs_are_left_alone(world: World) -> None:
    others = [
        {"number": "1", "state": "PENDING", "name": "devbox"},
        {"number": "2", "state": "PENDING", "name": "cpu.b"},
    ]
    world.set_slurm(jobs=others)
    world.server.make(task="a", options="")
    world.look()
    assert world.slurm()["jobs"] == others
    assert world.server.entries["gpu"] == ["a"]
