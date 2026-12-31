#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/%u/logs/%x-%A_%a.out
# Runs one ClearML task in its container. The autoscaler sets TASK_ID, TASK_IMAGE, TASK_IMAGE_OPTIONS, TASK_SETUP and
# the variables named in PASSED.
set -euo pipefail

mkdir -p "$SLURM_TMPDIR/tmp" "$SLURM_TMPDIR/home"
if [ -d ~/.ssh ]; then cp -r ~/.ssh "$SLURM_TMPDIR/home/.ssh"; fi

image=${TASK_IMAGE:?"The task has no container image"}
case $image in *://* | /*) ;; *) image=docker://$image ;; esac
read -ra options <<< "$TASK_IMAGE_OPTIONS"
if [ -n "${SLURM_JOB_GPUS:-}" ]; then options+=(--nv); fi

for name in $PASSED; do export "SINGULARITYENV_$name=${!name}"; done

exec singularity exec --containall --cleanenv "${options[@]}" \
    --bind "$SLURM_TMPDIR/tmp":/tmp \
    --bind "$SLURM_TMPDIR/home":"$HOME" \
    "$image" bash -c "$TASK_SETUP
exec clearml-agent execute --full-monitoring --id $TASK_ID"
