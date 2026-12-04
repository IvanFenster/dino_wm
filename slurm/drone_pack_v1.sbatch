#!/bin/bash
# [ARPL-WM] Pack drone dataset v1 raw episodes into the DINO-WM layout ($WM/data/drone_v1/packed/<split>/).
# Needs no GPU, but uses the same cheap GPU queue as collection so the account and QoS are known to work
# (about 30 to 60 min, ~5 SU). Run after collection finished:
#   sbatch --dependency=afterok:<collection array job id> slurm/drone_pack_v1.sbatch
# Train is packed with a mode mix (default 400 planned, 400 detour, 200 explore) into packed/train. Another mix:
#   MIX=planned=1000 NAME=train_planned sbatch slurm/drone_pack_v1.sbatch    (PACK_SPLITS=train packs only train)
#SBATCH --job-name=drone_v1_pack
#SBATCH --account=fc_auto
#SBATCH --partition=savio3_gpu
#SBATCH --qos=gtx2080_gpu3_normal
#SBATCH --gres=gpu:GTX2080TI:1
#SBATCH --cpus-per-task=2
#SBATCH --time=03:00:00
#SBATCH --output=slurm/logs/%x_%j.out
set -eo pipefail
export ARPL_CONDA_ENV=${ARPL_CONDA_ENV:-/global/scratch/users/$USER/conda/drone_env}
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}/slurm/env.sh"
OUT=${DRONE_OUT:-$WM/data/drone_v1}
cd "$ARPL_REPO"
python scripts/drone/collect.py --pack --out "$OUT" --mix "${MIX:-planned=400,detour=400,explore=200}" \
    --pack-name "${NAME:-train}" ${PACK_SPLITS:+--pack-splits "$PACK_SPLITS"}
du -sh "$OUT"/raw/* "$OUT"/packed/*
