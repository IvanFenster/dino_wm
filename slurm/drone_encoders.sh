#!/bin/bash
# [ARPL-WM] The drone encoder comparison: 3 encoders x 3 proprio modes = 9 runs. Run on a login node, from the repo root:
#   bash slurm/drone_encoders.sh smoke    # 9 short jobs (1 epoch, 40 flights) + 1 job that tests resuming
#   bash slurm/drone_encoders.sh check    # table: which smoke tests passed, GPU memory, estimated time and SU
#   bash slurm/drone_encoders.sh train    # the 9 real runs; refuses to start unless the check passes
#   bash slurm/drone_encoders.sh list     # print the commands without submitting anything
# First: scripts/drone/feature_stats.py --out $WM/outputs/feature_stats.json. It gives the combined encoder's
# depth_scale and downloads both encoders' weights once, so the 9 jobs don't all write to the same cache.
# Settings: EPOCHS (20), ONLY=<regex on run names>, SMOKE_TAG (git commit), FORCE=1 (train without a passed check).
# Running `train` again resumes unfinished runs and skips those still in the queue.
# Jobs read the code when they start: don't switch branch or pull while they are still pending.
set -euo pipefail
MODE=${1:?usage: bash slurm/drone_encoders.sh smoke|check|train|list}
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export WM=${WM:-/global/scratch/users/$USER/arpl_wm}
EPOCHS=${EPOCHS:-20}
STATS=${STATS:-$WM/outputs/feature_stats.json}
TAG=${SMOKE_TAG:-$(git rev-parse --short HEAD)}
[ -f "$STATS" ] || { echo "Missing $STATS: run scripts/drone/feature_stats.py first (see the header)."; exit 1; }
SCALE=$(python3 -c "import json,sys; print(round(json.load(open(sys.argv[1]))['depth_scale'], 4))" "$STATS")

BASE="env=drone_nav frameskip=5 num_hist=3 has_decoder=False model.train_decoder=False"
declare -A ENC=(
    [dino]="encoder=dino"
    [defm]="encoder=defm env.dataset.return_depth=true"
    [dinodefm]="encoder=dino_defm env.dataset.return_depth=true encoder.depth_scale=$SCALE"
)
declare -A PROP=([nopos]=no_position [full]=full [none]=none)

QUEUED=$( { squeue -u "$USER" -h -o %j 2>/dev/null || true; } )
submit() {  # submit <job name> <run> <target epoch> "<sbatch options>" <overrides...>; sets JOB
    local job=$1 run=$2 target=$3 opts=$4; shift 4
    JOB=
    if grep -qx "$job" <<< "$QUEUED"; then echo "$job: already in the queue, skipped"; return; fi
    if [ "$MODE" = list ]; then echo "sbatch --job-name=$job $opts slurm/train.sbatch $run $target $*"; return; fi
    JOB=$(sbatch --parsable --job-name="$job" $opts slurm/train.sbatch "$run" "$target" "$@")
    echo "$job: job $JOB"
}
check() { python3 scripts/drone/check_smoke.py --wm "$WM" --tag "$TAG" --stats "$STATS" --epochs "$EPOCHS"; }

[ "$MODE" = check ] && { check; exit; }
if [ "$MODE" = train ] && [ "${FORCE:-0}" != 1 ]; then
    check || { echo "Not launching: fix the smoke test first (FORCE=1 overrides)."; exit 1; }
fi
[[ "$MODE" =~ ^(smoke|train|list)$ ]] || { echo "unknown mode $MODE"; exit 1; }
[ "$MODE" = smoke ] && echo "Smoke tests for commit $TAG, depth_scale $SCALE"

for p in nopos full none; do
    for e in dino defm dinodefm; do
        name=${e}_$p
        [[ "$name" =~ ${ONLY:-.} ]] || continue
        args="$BASE ${ENC[$e]} env.dataset.proprio_mode=${PROP[$p]}"
        if [ "$MODE" = smoke ]; then
            submit "smoke_${TAG}_$name" "smoke_${TAG}_$name" 1 "--time=01:00:00" $args env.dataset.n_rollout=40
            if [ "$name" = dinodefm_nopos ] && [ -n "$JOB" ]; then   # same run, epoch 2: tests resuming
                submit "smoke_${TAG}_resume" "smoke_${TAG}_$name" 2 "--time=01:00:00 --dependency=afterok:$JOB" \
                    $args env.dataset.n_rollout=40
            fi
        else
            submit "drone_v1_$name" "drone_v1_$name" "$EPOCHS" "" $args
        fi
    done
done
