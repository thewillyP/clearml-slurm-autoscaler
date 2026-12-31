# clearml-slurm-autoscaler

Runs the tasks of [ClearML](https://clear.ml) queues as Slurm jobs, one job per task. Every task can bring its own
`sbatch` options, and it works with any ClearML server.

## Start it

```
clearml-slurm-autoscaler \
    --scripts scripts \
    --arrays arrays \
    --max-jobs 1950 \
    --every 30 \
    --through 'bash -c' \
    --pass CLEARML_API_HOST CLEARML_WEB_HOST CLEARML_FILES_HOST CLEARML_API_ACCESS_KEY CLEARML_API_SECRET_KEY
```

| option | |
|---|---|
| `--scripts` | a folder with one `sbatch` script per queue: `gpu.sh` runs the tasks of the queue `gpu` |
| `--arrays` | a folder that remembers which job runs which task. Keep it when you start again |
| `--max-jobs` | submit nothing while you have this many Slurm jobs, counting all your jobs |
| `--every` | seconds between two looks at the queues |
| `--through` | what runs a Slurm command: `'bash -c'` on a machine with Slurm, `'ssh <host>'` from anywhere else |
| `--pass` | environment variables that every job gets, or nothing |

Tasks in a row with the same options go to Slurm as one job array, as long as Slurm's `MaxArraySize` allows. Many
clusters limit how many requests a user may send, and an array is one request. Each task still has a job of its own,
like `123_4`, that starts, ends, is preempted and is cancelled alone.

With `ssh`, share one login: `'ssh -o ControlMaster=auto -o ControlPath=/tmp/slurm -o ControlPersist=yes <host>'`.

It finds the ClearML server through the usual `CLEARML_API_HOST`, `CLEARML_API_ACCESS_KEY` and `CLEARML_API_SECRET_KEY`.
The image `ghcr.io/thewillyp/clearml-slurm-autoscaler:latest` has it installed, for Intel and ARM.

Use one autoscaler per queue. The passed variables become part of the job script, which Slurm shows only to you and its
administrators, and may keep. To keep keys out of it, pass nothing and let the script of the queue read them from a file
that only you can open.

## The script of a queue

It is a normal `sbatch` script. Its `#SBATCH` lines are the defaults for the queue.
[`scripts/example.sh`](scripts/example.sh) runs the task in a Singularity container. Copy it, name it after your queue and
set the account, the log folder and the defaults. The log folder must exist.

These variables are set in it:

| variable | |
|---|---|
| `TASK_ID` | the task to run, with `clearml-agent execute --full-monitoring --id "$TASK_ID"` |
| `TASK_IMAGE`, `TASK_IMAGE_OPTIONS`, `TASK_SETUP` | the image, arguments and setup script in the task's `Container` section |
| `CLEARML_WORKER_ID` | the name of the job in ClearML. The agent must get it |
| `PASSED` | the names of the variables the container needs |

The image needs `clearml-agent`. Without `--full-monitoring`, aborting a running task in ClearML does nothing.

## The options of a task

A task sets its own options in the hyperparameter `options` of the section `slurm`. They win over the script:

```python
task.connect({"options": "--time=12:00:00 --mem=64G --gres=gpu:l40s:1"}, name="slurm")
```

They can also be edited in the web page before the task is queued. All `sbatch` options work, except `--job-name`, which
the autoscaler needs for itself, and `--array`, because it makes the arrays.

## What happens to a task

While its job waits in Slurm's line, a task of the queue `gpu` is in the queue `gpu-in-slurm`.

| | |
|---|---|
| Slurm refuses the options | the task fails and shows Slurm's message |
| the job ends early: time limit, broken node, missing image | the task fails and shows how the job ended |
| the job is preempted and Slurm runs it again | the task goes back in line and continues with the same job |
| you abort, dequeue or delete a task that waits | its job is cancelled |
| you abort a task that runs | the agent stops it and the job ends |
| you change the options and queue the task again | it gets a new job |
| Slurm or the ClearML server is away | tasks stay in their queue until it is back |
| the autoscaler stops | jobs go on, and the next start picks them up |

If the autoscaler is killed in the moment it submits an array, the tasks of that array fail with a message instead of
being lost.

## Change something

`uv sync`, then `uv run pytest`. The tests use stand-ins for ClearML and Slurm.
