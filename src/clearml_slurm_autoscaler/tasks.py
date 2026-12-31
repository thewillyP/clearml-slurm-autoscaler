import itertools
import json
import re
import time
from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from clearml.backend_api.session.client import APIClient, APIError

LIVE = {"queued", "in_progress"}
PAGE = 500
FIELDS = [
    "id",
    "status",
    "status_reason",
    "status_changed",
    "last_worker",
    "container",
    "execution.queue",
    "hyperparams.slurm.options",
]


@dataclass(frozen=True)
class Task:
    id: str
    status: str
    reason: str
    since: datetime
    worker: str
    queue: str
    image: str
    image_options: str
    setup: str
    slurm_options: str


def queue_named(clearml: APIClient, name: str) -> str:
    found = clearml.queues.get_all(name=f"^{re.escape(name)}$", only_fields=["id"])
    return found[0].id if len(found) > 0 else clearml.queues.create(name=name).id


def tasks_in(clearml: APIClient, queue: str) -> list[str]:
    return [entry.task for entry in clearml.queues.get_by_id(queue).entries]


def read_task(found: Any) -> Task:
    container = found.container or {}
    slurm = (found.hyperparams or {}).get("slurm", {})
    return Task(
        id=found.id,
        status=str(found.status),
        reason=found.status_reason or "",
        since=found.status_changed,
        worker=found.last_worker or "",
        queue=(found.execution and found.execution.queue) or "",
        image=container.get("image") or "",
        image_options=container.get("arguments") or "",
        setup=container.get("setup_shell_script") or "",
        slurm_options=slurm["options"].value if "options" in slurm else "",
    )


def tasks_with(clearml: APIClient, ids: Collection[str]) -> dict[str, Task]:
    pages = itertools.batched(ids, PAGE, strict=False)
    found = (clearml.tasks.get_all(id=list(page), only_fields=FIELDS, search_hidden=True) for page in pages)
    return {task.id: read_task(task) for page in found for task in page}


def running_tasks(clearml: APIClient) -> list[Task]:
    pages = (
        clearml.tasks.get_all(
            status=["in_progress"],
            only_fields=FIELDS,
            order_by=["created"],
            page=page,
            page_size=PAGE,
            search_hidden=True,
        )
        for page in itertools.count()
    )
    return [read_task(task) for found in itertools.takewhile(len, pages) for task in found]


def take_out(clearml: APIClient, task: str, queue: str) -> bool:
    try:
        return clearml.queues.remove_task(queue=queue, task=task).removed > 0
    except APIError:
        return False


def say(clearml: APIClient, task: str, text: str) -> None:
    event = {
        "type": "log",
        "level": "INFO",
        "task": task,
        "worker": "clearml-slurm-autoscaler",
        "msg": text,
        "timestamp": int(time.time() * 1000),
    }
    clearml.session.send_request(
        service="events",
        action="add_batch",
        data=json.dumps(event).encode(),
        headers={"Content-Type": "application/json-lines"},
    )
    print(f"{task}: {text}", flush=True)


def fail(clearml: APIClient, task: str, reason: str) -> None:
    say(clearml=clearml, task=task, text=reason)
    clearml.tasks.failed(task=task, status_reason=reason, status_message=reason, force=True)
