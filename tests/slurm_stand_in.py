import argparse
import fcntl
import json
import shlex
import sys
from pathlib import Path

folder = Path(sys.argv[1])
name, *given = shlex.split(sys.argv[2])
lock = (folder / "lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX)
state = json.loads((folder / "state.json").read_text())


def refuse(message: str) -> None:
    print(message, file=sys.stderr)
    sys.exit(state["exit_code"])


if state["away"]:
    refuse("Unable to contact slurm controller")
match name:
    case "squeue":
        for job in state["jobs"]:
            print("|".join((job["number"], job["state"], job["name"])))
    case "scontrol":
        print(f"MaxArraySize            = {state['longest_array']}")
    case "sbatch":
        parser = argparse.ArgumentParser()
        parser.add_argument("--parsable", action="store_true")
        parser.add_argument("--job-name")
        parser.add_argument("--array")
        options, others = parser.parse_known_args(given)
        number = str(len(state["jobs"]) + 1)
        job = {"state": "PENDING", "name": options.job_name, "options": others, "script": sys.stdin.read()}
        state["requests"] += 1
        if state["refusal"] is None or state["submits_anyway"]:
            state["jobs"] += [{**job, "number": f"{number}_{index}"} for index in options.array.split(",")]
        state["away"] = state["goes_away"]
        (folder / "state.json").write_text(json.dumps(state))
        if state["refusal"] is not None:
            refuse(state["refusal"])
        print(number)
    case "scancel":
        for job in state["jobs"]:
            if job["number"] in given:
                job["state"] = "CANCELLED"
        (folder / "state.json").write_text(json.dumps(state))
