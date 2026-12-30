import itertools
import shlex
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from clearml.backend_api.session.client import APIClient

from .slurm import IN_LINE, OVER, Job, Slurm, SlurmError, TryAgain, cancel, jobs_of, submit
from .tasks import Task, fail, queue_named, running_tasks, say, take_out, tasks_in, tasks_with

AGENT_GOT_SIGNAL = "user abort"
TIME_TO_REPORT = timedelta(minutes=1)
TIME_TO_END = timedelta(minutes=5)
JOBS_AT_ONCE = 8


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


def job_name(place: Place, task: str) -> str:
    return f"{place.queue}.{task}"


def jobs_by_task(place: Place, jobs: Sequence[Job]) -> dict[str, Job]:
    named = ((job.name.rpartition("."), job) for job in jobs)
    return {task: job for (queue, _, task), job in named if queue == place.queue}


def worker_of(place: Place, number: str) -> str:
    return f"{place.queue}:{number}"


def script_for(place: Place, task: Task, passed: Mapping[str, str]) -> str:
    variables = {
        **passed,
        "PASSED": " ".join([*passed, "CLEARML_WORKER_ID"]),
        "TASK_ID": task.id,
        "TASK_IMAGE": task.image,
        "TASK_IMAGE_OPTIONS": task.image_options,
        "TASK_SETUP": task.setup,
    }
    exports = [f"export {name}={shlex.quote(value)}\n" for name, value in variables.items()]
    worker = f'export CLEARML_WORKER_ID="{worker_of(place=place, number="$SLURM_JOB_ID")}"\n'
    lines = place.script.splitlines(keepends=True)
    top = list(itertools.takewhile(lambda line: line.startswith("#") or not line.strip(), lines))
    return "".join([*top, *exports, worker, *lines[len(top) :]])


def age(task: Task) -> timedelta:
    return datetime.now(UTC) - task.since


def is_wanted(place: Place, job: Job, task: Task | None, handed_over: bool) -> bool:
    if task is None:
        return False
    in_line = job.state in IN_LINE
    match task.status:
        case "queued":
            return handed_over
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


def give_back(clearml: APIClient, place: Place, task: Task) -> None:
    clearml.queues.add_task(queue=place.waiting, task=task.id)
    clearml.queues.move_task_to_front(queue=place.waiting, task=task.id)
    take_out(clearml=clearml, task=task.id, queue=place.in_slurm)


def give_up(clearml: APIClient, place: Place, task: Task, reason: str) -> None:
    fail(clearml=clearml, task=task.id, reason=reason)
    take_out(clearml=clearml, task=task.id, queue=place.in_slurm)


def arrived_anyway(slurm: Slurm, place: Place, task: Task) -> bool:
    return any(job.name == job_name(place=place, task=task.id) and job.state not in OVER for job in jobs_of(slurm))


def hand_over(autoscaler: Autoscaler, place: Place, task: Task) -> None:
    clearml = autoscaler.clearml
    try:
        number = submit(
            slurm=autoscaler.slurm,
            script=script_for(place=place, task=task, passed=autoscaler.passed),
            options=shlex.split(task.slurm_options),
            name=job_name(place=place, task=task.id),
        )
    except ValueError as unreadable:
        give_up(clearml=clearml, place=place, task=task, reason=f"Cannot read slurm/options: {unreadable}")
    except SlurmError as trouble:
        try:
            arrived = arrived_anyway(slurm=autoscaler.slurm, place=place, task=task)
        except SlurmError:
            give_back(clearml=clearml, place=place, task=task)
            raise
        match arrived, trouble:
            case False, TryAgain():
                give_back(clearml=clearml, place=place, task=task)
                raise
            case False, _:
                give_up(clearml=clearml, place=place, task=task, reason=f"Slurm refused the job: {trouble}")
    else:
        say(clearml=clearml, task=task.id, text=f"Handed to Slurm as job {number}")


def fill(autoscaler: Autoscaler, place: Place, alive: Mapping[str, Job], room: int) -> int:
    clearml = autoscaler.clearml
    waiting = tasks_in(clearml=clearml, queue=place.waiting)
    tasks = tasks_with(clearml=clearml, ids=waiting)
    for id in waiting:
        if id not in tasks or tasks[id].status != "queued":
            take_out(clearml=clearml, task=id, queue=place.waiting)
    ready = [tasks[id] for id in waiting if id in tasks and tasks[id].status == "queued" and id not in alive]
    chosen = list(itertools.islice(ready, max(room, 0)))

    def send(task: Task) -> None:
        if claim(clearml=clearml, place=place, task=task):
            hand_over(autoscaler=autoscaler, place=place, task=task)

    with ThreadPoolExecutor(max_workers=JOBS_AT_ONCE) as pool:
        for together in itertools.batched(chosen, JOBS_AT_ONCE, strict=False):
            if autoscaler.stopping():
                break
            list(pool.map(send, together))
    return len(chosen)


def step(autoscaler: Autoscaler) -> None:
    jobs = jobs_of(autoscaler.slurm)
    alive = [job for job in jobs if job.state not in OVER]
    ended = [job for job in jobs if job.state in OVER]
    running = running_tasks(autoscaler.clearml)
    room = autoscaler.max_jobs - len(alive)
    for place in autoscaler.places:
        alive_here = jobs_by_task(place=place, jobs=alive)
        ended_here = jobs_by_task(place=place, jobs=ended)
        look_after_jobs(autoscaler=autoscaler, place=place, alive=alive_here)
        fail_tasks_without_job(
            autoscaler=autoscaler,
            place=place,
            alive=alive_here,
            ended=ended_here,
            running=running,
        )
        room -= fill(autoscaler=autoscaler, place=place, alive=alive_here, room=room)
