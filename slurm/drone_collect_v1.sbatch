#!/bin/bash
# [ARPL-WM] Drone dataset v1: all 47 collection jobs as one Slurm array. Submit from the repo root:
#   sbatch --array=0 slurm/drone_collect_v1.sbatch            # one train shard first, to check timing
#   sbatch --array=1-46 slurm/drone_collect_v1.sbatch         # the rest
#   BACKEND=gpu sbatch slurm/drone_collect_v1.sbatch          # if the notebook benchmark says GPU physics is faster
# Array task -> work (see drone_sim.collect.SPLITS):
#   0-29   train, room 0, episodes 100*i .. 100*i+99   (0-999 planned, 1000-1999 detour, 2000-2999 explore)
#   30-32  heldout, room 0, episodes 100*(i-30) ..      (100 planned, 100 detour, 100 explore; never trained on)
#   33-35  plan_visible / plan_hidden / plan_free, room 0, 100 each (planning tasks, with 8 goal views each)
#   36-45  newrooms, room i-35 (rooms 1-10), 30 episodes each
#   46     pose grid of room 0: RGB-D every 0.5 m x 16 headings, no flying (scripts/drone/render_views.py)
# Output: $WM/data/drone_v1/{raw/<split>/, posegrid/, logs/}. Rerunning skips finished episodes, so resubmit a
# task that ran out of time. Then pack once every task is done (train with the chosen mode mix):
#   sbatch --dependency=afterok:<array job id> slurm/drone_pack_v1.sbatch
# Check all tasks at once (one row per task, flags incomplete tasks and mixed code versions):
#   python scripts/drone/summary.py --out $WM/data/drone_v1
# GTX 2080 Ti, 2 CPUs: 7.34 SU per hour per task. Only the time actually used is charged.
#SBATCH --job-name=drone_v1
#SBATCH --account=fc_auto
#SBATCH --partition=savio3_gpu
#SBATCH --qos=gtx2080_gpu3_normal
#SBATCH --gres=gpu:GTX2080TI:1
#SBATCH --cpus-per-task=2
#SBATCH --time=03:00:00
#SBATCH --array=0-46
#SBATCH --output=slurm/logs/%x_%A_%a.out
set -eo pipefail
export ARPL_CONDA_ENV=${ARPL_CONDA_ENV:-/global/scratch/users/$USER/conda/drone_env}
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}/slurm/env.sh"
export TRANSPORT_WORLD=${TRANSPORT_WORLD:-$WM/src/transport-world}
export ARPL_EGL_DIR=$WM/cache/egl_${SLURM_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}
OUT=${DRONE_OUT:-$WM/data/drone_v1}
BACKEND=${BACKEND:-cpu}
I=${SLURM_ARRAY_TASK_ID:-0}
SCRIPT=scripts/drone/collect.py
if [ "$I" -le 29 ]; then
    ARGS="--split train --room-seed 0 --first $((I * 100)) --episodes 100"
elif [ "$I" -le 32 ]; then
    ARGS="--split heldout --room-seed 0 --first $(((I - 30) * 100)) --episodes 100"
elif [ "$I" -le 35 ]; then
    T=(plan_visible plan_hidden plan_free)
    ARGS="--split ${T[$((I - 33))]} --room-seed 0 --first 0 --episodes 100"
elif [ "$I" -le 45 ]; then
    ARGS="--split newrooms --room-seed $((I - 35)) --first 0 --episodes 30"
else
    SCRIPT=scripts/drone/render_views.py
    ARGS="--room-seed 0"
fi
cd "$ARPL_REPO"
arpl_record_run "$OUT/run_info" drone_v1 task=$I $ARGS --backend $BACKEND "$@"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python $SCRIPT --out "$OUT" $ARGS --backend "$BACKEND" "$@"
