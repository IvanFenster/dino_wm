#!/bin/bash
# [ARPL-WM] One GPU job that tests every variant of the drone encoder comparison before the long runs.
# Submit with: bash slurm/drone_encoders.sh smoke   (from the repo root; see that file)
#   1. scripts/drone/feature_stats.py, if its output doesn't exist yet: depth_scale and copy-baseline MSE
#   2. 1 epoch on 40 flights for each of the 9 variants, one after another, then one resume test
#   3. the pass/fail table
# Uses the same GPU type as the real runs, so the measured speed and memory carry over.
#SBATCH --job-name=drone_smoke
#SBATCH --account=fc_auto
#SBATCH --partition=savio4_gpu
#SBATCH --qos=a5k_gpu4_normal
#SBATCH --gres=gpu:A5000:1
#SBATCH --cpus-per-task=4
#SBATCH --time=03:00:00
#SBATCH --output=slurm/logs/%x_%j.out
set -eo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}/slurm/env.sh"
cd "$ARPL_REPO"
STATS=$WM/outputs/feature_stats.json
[ -f "$STATS" ] || python scripts/drone/feature_stats.py --data "$WM/data/drone_v1/packed/train" --out "$STATS"
bash slurm/drone_encoders.sh _smoke_in_job
