#!/bin/bash
# [ARPL-WM] Drone dataset v1: all 23 collection jobs as one Slurm array. Submit from the repo root:
#   sbatch slurm/drone_collect_v1.sbatch                      # everything (tasks 0-22)
#   sbatch --array=0 slurm/drone_collect_v1.sbatch            # one train shard first, to check timing
#   BACKEND=gpu sbatch slurm/drone_collect_v1.sbatch          # if the notebook benchmark says GPU physics is faster
# Array task -> work:
#   0-9    train, room 0, episodes 100*i .. 100*i+99      (1000 episodes, mixed modes)
#   10     test_visible, room 0, episodes 0-99            (planned, first goal visible at the start)
#   11     test_hidden,  room 0, episodes 0-99            (planned, first goal hidden behind a pillar)
#   12     test_free,    room 0, episodes 0-99            (planned, start/goal/heading drawn like train)
#   13-22  eval,  room i-12 (rooms 1-10), episodes 0-29   (30 per new room, mixed modes)
# Output: $WM/data/drone_v1/{raw/<split>/, logs/}. Rerunning skips finished episodes, so resubmit a
# task that ran out of time. Then pack into the DINO-WM layout once every task is done:
#   sbatch --dependency=afterok:<array job id> slurm/drone_pack_v1.sbatch
# GTX 2080 Ti, 2 CPUs: 7.34 SU per hour per task. Only the time actually used is charged.
#SBATCH --job-name=drone_v1
#SBATCH --account=fc_auto
#SBATCH --partition=savio3_gpu
#SBATCH --qos=gtx2080_gpu3_normal
#SBATCH --gres=gpu:GTX2080TI:1
#SBATCH --cpus-per-task=2
#SBATCH --time=03:00:00
#SBATCH --array=0-22
#SBATCH --output=slurm/logs/%x_%A_%a.out
set -eo pipefail
export ARPL_CONDA_ENV=${ARPL_CONDA_ENV:-/global/scratch/users/$USER/conda/drone_env}
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}/slurm/env.sh"
export TRANSPORT_WORLD=${TRANSPORT_WORLD:-$WM/src/transport-world}
export ARPL_EGL_DIR=$WM/cache/egl_${SLURM_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}
OUT=${DRONE_OUT:-$WM/data/drone_v1}
BACKEND=${BACKEND:-cpu}
I=${SLURM_ARRAY_TASK_ID:-0}
if [ "$I" -le 9 ]; then
    ARGS="--split train --room-seed 0 --first $((I * 100)) --episodes 100"
elif [ "$I" -le 12 ]; then
    T=(test_visible test_hidden test_free)
    ARGS="--split ${T[$((I - 10))]} --room-seed 0 --first 0 --episodes 100"
else
    ARGS="--split eval --room-seed $((I - 12)) --first 0 --episodes 30"
fi
cd "$ARPL_REPO"
arpl_record_run "$OUT/run_info" drone_v1 task=$I $ARGS --backend $BACKEND "$@"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python scripts/drone/collect.py --out "$OUT" $ARGS --backend "$BACKEND" "$@"
