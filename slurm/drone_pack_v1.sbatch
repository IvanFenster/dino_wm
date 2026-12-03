#!/bin/bash
# [ARPL-WM] Pack drone dataset v1 raw episodes into the DINO-WM layout ($WM/data/drone_v1/packed/<split>/).
# Needs no GPU, but uses the same cheap GPU queue as collection so the account and QoS are known to work
# (about 30 min, ~4 SU). Run after collection finished:
#   sbatch --dependency=afterok:<collection array job id> slurm/drone_pack_v1.sbatch
#SBATCH --job-name=drone_v1_pack
#SBATCH --account=fc_auto
#SBATCH --partition=savio3_gpu
#SBATCH --qos=gtx2080_gpu3_normal
#SBATCH --gres=gpu:GTX2080TI:1
#SBATCH --cpus-per-task=2
#SBATCH --time=02:00:00
#SBATCH --output=slurm/logs/%x_%j.out
set -eo pipefail
export ARPL_CONDA_ENV=${ARPL_CONDA_ENV:-/global/scratch/users/$USER/conda/drone_env}
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}/slurm/env.sh"
OUT=${DRONE_OUT:-$WM/data/drone_v1}
cd "$ARPL_REPO"
python scripts/drone/collect.py --pack --out "$OUT"
du -sh "$OUT"/raw/* "$OUT"/packed/*
