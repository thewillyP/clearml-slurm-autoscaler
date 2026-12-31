import itertools
import shlex
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from clearml.backend_api.session.client import APIClient

from .slurm import IN_LINE, OVER, Job, Slurm, SlurmError, TryAgain, cancel, jobs_of, longest_array, submit
from .tasks import Task, fail, queue_named, running_tasks, say, take_out, tasks_in, tasks_with

AGENT_GOT_SIGNAL = "user abort"
TIME_TO_REPORT = timedelta(minutes=1)
TIME_TO_END = timedelta(minutes=5)
CALLS_AT_ONCE = 8


@dataclass(frozen=True)
class Place:
    queue: str
    waiting: str
    in_slurm: str
    script: str


@dataclass(frozen=True)
class Autoscaler:
    clearml: APIClient
    slurm: Slurm
    arrays: Path
    places: Sequence[Place]
    max_jobs: int
    passed: Mapping[str, str]
    stopping: Callable[[], bool]


def place_for(clearml: APIClient, queue: str, script: str) -> Place:
    return Place(
        queue=queue,
        waiting=queue_named(clearml=clearml, name=queue),
        in_slurm=queue_named(clearml=clearml, name=f"{queue}-in-slurm"),
        script=script,
    )


def jobs_by_task(arrays: Path, place: Place, jobs: Sequence[Job]) -> dict[str, Job]:
    ours = [job for job in jobs if job.name.rpartition(".")[0] == place.queue and (arrays / job.name).exists()]
    tasks = {name: (arrays / name).read_text().splitlines() for name in {job.name for job in ours}}
    return {
        task: job
        for job in ours
        for index, task in enumerate(tasks[job.name])
        if "_" not in job.number or job.number.endswith(f"_{index}")
    }


def worker_of(place: Place, number: str) -> str:
    return f"{place.queue}:{number}"


def exports(variables: Mapping[str, str]) -> str:
    return "".join(f"export {name}={shlex.quote(value)}\n" for name, value in variables.items())


def script_for(place: Place, tasks: Sequence[Task], passed: Mapping[str, str]) -> str:
    shared = exports({**passed, "PASSED": " ".join([*passed, "CLEARML_WORKER_ID"])})
    number = "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    worker = f'export CLEARML_WORKER_ID="{worker_of(place=place, number=number)}"\n'
    own = [
        exports(
            {
                "TASK_ID": task.id,
                "TASK_IMAGE": task.image,
                "TASK_IMAGE_OPTIONS": task.image_options,
                "TASK_SETUP": task.setup,
            }
        )
        for task in tasks
    ]
    cases = [f"{index})\n{variables};;\n" for index, variables in enumerate(own)]
    lines = place.script.splitlines(keepends=True)
    top = list(itertools.takewhile(lambda line: line.startswith("#") or not line.strip(), lines))
    return "".join([*top, shared, worker, "case $SLURM_ARRAY_TASK_ID in\n", *cases, "esac\n", *lines[len(top) :]])


def age(task: Task) -> timedelta:
    return datetime.now(UTC) - task.since


def is_wanted(place: Place, job: Job, task: Task | None, handed_over: bool) -> bool:
    if task is None:
        return False
    in_line = job.state in IN_LINE
    match task.status:
        case "queued":
            return handed_over if in_line else task.queue == place.in_slurm
        case "in_progress":
            runs_elsewhere = age(task) > TIME_TO_REPORT and task.worker != worker_of(place=place, number=job.number)
            return not (in_line and runs_elsewhere)
        case _:
            return not in_line and age(task) < TIME_TO_END


def claim(clearml: APIClient, place: Place, task: Task) -> bool:
    if task.id not in tasks_in(clearml=clearml, queue=place.in_slurm):
        clearml.queues.add_task(queue=place.in_slurm, task=task.id)
    claimed = take_out(clearml=clearml, task=task.id, queue=place.waiting)
    if not claimed:
        take_out(clearml=clearml, task=task.id, queue=place.in_slurm)
    return claimed


def was_interrupted(place: Place, job: Job, task: Task) -> bool:
    ours = task.worker == worker_of(place=place, number=job.number)
    return ours and task.status == "stopped" and task.reason == AGENT_GOT_SIGNAL


def look_after_jobs(autoscaler: Autoscaler, place: Place, alive: Mapping[str, Job]) -> None:
    clearml = autoscaler.clearml
    tasks = tasks_with(clearml=clearml, ids=alive.keys())
    handed_over = set(tasks_in(clearml=clearml, queue=place.in_slurm))
    unwanted: list[Job] = []
    for id, job in alive.items():
        task = tasks.get(id)
        if task is not None and was_interrupted(place=place, job=job, task=task):
            if job.state in IN_LINE:
                say(clearml=clearml, task=id, text=f"Slurm put job {job.number} back in line")
                clearml.tasks.enqueue(task=id, queue=place.waiting)
                claim(clearml=clearml, place=place, task=task)
        elif not is_wanted(place=place, job=job, task=task, handed_over=id in handed_over):
            print(f"{id}: cancelling Slurm job {job.number}", flush=True)
            unwanted.append(job)
    cancel(slurm=autoscaler.slurm, jobs=unwanted)


def fail_tasks_without_job(
    autoscaler: Autoscaler,
    place: Place,
    alive: Mapping[str, Job],
    ended: Mapping[str, Job],
    running: Sequence[Task],
) -> None:
    clearml = autoscaler.clearml
    handed_over = [id for id in tasks_in(clearml=clearml, queue=place.in_slurm) if id not in alive]
    over = {id: job for id, job in ended.items() if id not in alive}
    tasks = tasks_with(clearml=clearml, ids={*handed_over, *over})
    never_started = [id for id in handed_over if id in tasks and tasks[id].status == "queued"]
    interrupted = [
        id for id, job in over.items() if id in tasks and was_interrupted(place=place, job=job, task=tasks[id])
    ]
    vanished = [
        task.id
        for task in running
        if task.worker.startswith(worker_of(place=place, number=""))
        and task.id not in alive
        and age(task) > TIME_TO_REPORT
    ]
    for id in (*never_started, *interrupted, *vanished):
        reason = (
            f"Slurm job {ended[id].number} ended: {ended[id].state}"
            if id in ended
            else "Slurm does not know its job anymore"
        )
        fail(clearml=clearml, task=id, reason=reason)
    for id in handed_over:
        take_out(clearml=clearml, task=id, queue=place.in_slurm)


def give_back(clearml: APIClient, place: Place, tasks: Sequence[Task], pool: ThreadPoolExecutor) -> None:
    def put_back(task: Task) -> None:
        clearml.queues.add_task(queue=place.waiting, task=task.id)
        take_out(clearml=clearml, task=task.id, queue=place.in_slurm)

    list(pool.map(put_back, tasks))
    for task in reversed(tasks):
        clearml.queues.move_task_to_front(queue=place.waiting, task=task.id)


def give_up(clearml: APIClient, place: Place, tasks: Sequence[Task], reason: str, pool: ThreadPoolExecutor) -> None:
    def end(task: Task) -> None:
        fail(clearml=clearml, task=task.id, reason=reason)
        take_out(clearml=clearml, task=task.id, queue=place.in_slurm)

    list(pool.map(end, tasks))


def hand_over(autoscaler: Autoscaler, place: Place, tasks: Sequence[Task], pool: ThreadPoolExecutor) -> None:
    clearml = autoscaler.clearml
    first, *_ = tasks
    name = f"{place.queue}.{uuid4().hex}"
    (autoscaler.arrays / name).write_text("\n".join(task.id for task in tasks))
    try:
        number = submit(
            slurm=autoscaler.slurm,
            script=script_for(place=place, tasks=tasks, passed=autoscaler.passed),
            options=shlex.split(first.slurm_options),
            name=name,
            size=len(tasks),
        )
    except ValueError as unreadable:
        reason = f"Cannot read slurm/options: {unreadable}"
        give_up(clearml=clearml, place=place, tasks=tasks, reason=reason, pool=pool)
    except SlurmError as trouble:
        try:
            arrived = any(job.name == name and job.state not in OVER for job in jobs_of(autoscaler.slurm))
        except SlurmError:
            give_back(clearml=clearml, place=place, tasks=tasks, pool=pool)
            raise
        match arrived, trouble:
            case False, TryAgain():
                give_back(clearml=clearml, place=place, tasks=tasks, pool=pool)
                raise
            case False, _:
                reason = f"Slurm refused the job: {trouble}"
                give_up(clearml=clearml, place=place, tasks=tasks, reason=reason, pool=pool)
    else:
        told = [f"Handed to Slurm as job {number}_{index}" for index, _ in enumerate(tasks)]
        list(pool.map(lambda task, text: say(clearml=clearml, task=task.id, text=text), tasks, told))


def fill(autoscaler: Autoscaler, place: Place, alive: Mapping[str, Job], room: int) -> int:
    clearml = autoscaler.clearml
    waiting = tasks_in(clearml=clearml, queue=place.waiting)
    tasks = tasks_with(clearml=clearml, ids=waiting)
    for id in waiting:
        if id not in tasks or tasks[id].status != "queued":
            take_out(clearml=clearml, task=id, queue=place.waiting)
    ready = [tasks[id] for id in waiting if id in tasks and tasks[id].status == "queued" and id not in alive]
    chosen = list(itertools.islice(ready, max(room, 0)))
    if not chosen:
        return 0
    longest = longest_array(autoscaler.slurm)
    arrays = [
        array
        for _, alike in itertools.groupby(chosen, key=lambda task: task.slurm_options)
        for array in itertools.batched(alike, longest, strict=False)
    ]
    with ThreadPoolExecutor(max_workers=CALLS_AT_ONCE) as pool:
        for array in arrays:
            if autoscaler.stopping():
                break
            claims = [pool.submit(claim, clearml=clearml, place=place, task=task) for task in array]
            wait(claims)
            claimed = [
                task for task, ours in zip(array, claims, strict=True) if ours.exception() is None and ours.result()
            ]
            if claimed:
                hand_over(autoscaler=autoscaler, place=place, tasks=claimed, pool=pool)
            for ours in claims:
                ours.result()
    return len(chosen)


def step(autoscaler: Autoscaler) -> None:
    jobs = jobs_of(autoscaler.slurm)
    alive = [job for job in jobs if job.state not in OVER]
    ended = [job for job in jobs if job.state in OVER]
    running = running_tasks(autoscaler.clearml)
    room = autoscaler.max_jobs - len(alive)
    for place in autoscaler.places:
        alive_here = jobs_by_task(arrays=autoscaler.arrays, place=place, jobs=alive)
        ended_here = jobs_by_task(arrays=autoscaler.arrays, place=place, jobs=ended)
        look_after_jobs(autoscaler=autoscaler, place=place, alive=alive_here)
        fail_tasks_without_job(
            autoscaler=autoscaler,
            place=place,
            alive=alive_here,
            ended=ended_here,
            running=running,
        )
        room -= fill(autoscaler=autoscaler, place=place, alive=alive_here, room=room)
