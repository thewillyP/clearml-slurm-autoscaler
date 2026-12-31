import argparse
import os
import shlex
import signal
import threading
from pathlib import Path

import requests
from clearml.backend_api.session.client import APIClient, APIError
from clearml.backend_api.session.session import LoginError

from .autoscaler import Autoscaler, place_for, step
from .slurm import Slurm, SlurmError


def main() -> None:
    parser = argparse.ArgumentParser(description="Runs the tasks of ClearML queues as Slurm jobs, one job per task.")
    parser.add_argument(
        "--scripts", required=True, type=Path, help="folder with one sbatch script per queue, <queue>.sh"
    )
    parser.add_argument("--arrays", required=True, type=Path, help="folder that remembers which job runs which task")
    parser.add_argument(
        "--max-jobs", required=True, type=int, help="submit nothing while you have this many Slurm jobs"
    )
    parser.add_argument("--every", required=True, type=float, help="seconds between two looks at the queues")
    parser.add_argument(
        "--through", required=True, help="what runs a Slurm command: 'bash -c' here, 'ssh <host>' elsewhere"
    )
    parser.add_argument("--pass", required=True, nargs="*", metavar="NAME", help="environment variables every job gets")
    given = vars(parser.parse_args())

    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    given["arrays"].mkdir(parents=True, exist_ok=True)
    clearml = APIClient()
    autoscaler = Autoscaler(
        clearml=clearml,
        slurm=Slurm(through=shlex.split(given["through"])),
        arrays=given["arrays"],
        places=[
            place_for(clearml=clearml, queue=script.stem, script=script.read_text())
            for script in sorted(given["scripts"].glob("*.sh"))
        ],
        max_jobs=given["max_jobs"],
        passed={name: os.environ[name] for name in given["pass"]},
        stopping=stop.is_set,
    )
    if not autoscaler.places:
        parser.error(f"no scripts in {given['scripts']}")
    print("Queues: " + ", ".join(place.queue for place in autoscaler.places), flush=True)
    while not stop.is_set():
        try:
            step(autoscaler)
        except (SlurmError, APIError, LoginError, requests.RequestException) as problem:
            print(f"Trying again in {given['every']:g} seconds: {problem}", flush=True)
        stop.wait(given["every"])
