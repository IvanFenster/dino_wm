#!/bin/bash
# [ARPL-WM] The drone encoder comparison. Run on a login node, from the repo root:
#   bash slurm/drone_encoders.sh smoke    # ONE GPU job: token stats, then a 1-epoch test (40 flights) of all 9 variants
#   bash slurm/drone_encoders.sh check    # table: which tests passed, GPU memory, estimated time and SU
#   bash slurm/drone_encoders.sh train    # the real runs in TRAIN (one job each); refuses unless their tests passed
#   bash slurm/drone_encoders.sh list     # print the training commands without submitting anything
# Once before all this: setup/drone_train_setup.sh creates the conda env dino_train that these jobs use.
# Variants: 3 encoders (dino, defm, dinodefm) x 3 proprio modes (nopos = no_position, full, none).
# Settings: EPOCHS (20), TRAIN="names" (all 9, most important first), SMOKE_TAG (git commit), FORCE=1 (train without passed tests).
# Running `train` again resumes unfinished runs and skips those still in the queue.
# Jobs read the code when they start: don't switch branch or pull while they are still pending.
set -euo pipefail
MODE=${1:?usage: bash slurm/drone_encoders.sh smoke|check|train|list}
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export WM=${WM:-/global/scratch/users/$USER/arpl_wm}
# Exported so the jobs use it, whatever env the submitting shell points to (slurm/env.sh sets dino_wm by default)
export ARPL_CONDA_ENV=${DRONE_TRAIN_ENV:-${ARPL_SCRATCH:-/global/scratch/users/$USER}/conda/dino_train}
export PYTHONNOUSERSITE=1
if [[ "$MODE" =~ ^(smoke|train)$ ]] && [ ! -f "$ARPL_CONDA_ENV/.drone_train_ready" ]; then
    echo "The training environment $ARPL_CONDA_ENV is not set up. Run setup/drone_train_setup.sh first (see its header)."; exit 1
fi
EPOCHS=${EPOCHS:-20}
TRAIN=${TRAIN:-dino_nopos defm_nopos dinodefm_nopos dino_full defm_full dino_none defm_none dinodefm_full dinodefm_none}
STATS=${STATS:-$WM/outputs/feature_stats.json}
export SMOKE_TAG=${SMOKE_TAG:-$(git rev-parse --short HEAD)}

if [ "$MODE" = smoke ]; then
    echo "Smoke tests for commit $SMOKE_TAG: job $(sbatch --parsable slurm/drone_smoke.sbatch)"
    exit
fi
[ -f "$STATS" ] || { echo "Missing $STATS: run the smoke job first, it creates this file."; exit 1; }
SCALE=$(python3 -c "import json,sys; print(round(json.load(open(sys.argv[1]))['depth_scale'], 4))" "$STATS")

overrides() {  # hydra overrides of one variant, e.g. dinodefm_nopos
    local prop
    case ${1#*_} in nopos) prop=no_position;; full) prop=full;; none) prop=none;; *) return 1;; esac
    echo -n "env=drone_nav frameskip=5 num_hist=3 has_decoder=False model.train_decoder=False env.dataset.proprio_mode=$prop "
    case ${1%%_*} in
        dino) echo "encoder=dino";;
        defm) echo "encoder=defm env.dataset.return_depth=true";;
        dinodefm) echo "encoder=dino_defm env.dataset.return_depth=true encoder.depth_scale=$SCALE";;
        *) return 1;;
    esac
}
check() {
    python3 scripts/drone/check_smoke.py --wm "$WM" --tag "$SMOKE_TAG" --stats "$STATS" --epochs "$EPOCHS" --train $TRAIN
}

case $MODE in
_smoke_in_job)   # called by slurm/drone_smoke.sbatch: one variant after another on the job's GPU
    export ARPL_LOG_EVERY=10     # sample GPU memory often enough for a run of a few minutes
    smoke() {  # smoke <variant> <target epoch> <session name>; a failure must not stop the other tests
        echo "=== $(date '+%H:%M:%S') $1, epoch $2"
        local args; args=$(overrides "$1")
        ARPL_SESSION=${SLURM_JOB_ID:-local}_$3 bash slurm/train.sbatch "smoke_${SMOKE_TAG}_$1" "$2" $args env.dataset.n_rollout=40 \
            || echo "=== $1 FAILED"
    }
    for p in nopos full none; do for e in dino defm dinodefm; do smoke "${e}_$p" 1 first; done; done
    smoke dinodefm_nopos 2 resume       # the same run again, up to epoch 2: tests resuming
    check || true
    ;;
check) check;;
train|list)
    for name in $TRAIN; do overrides "$name" > /dev/null || { echo "unknown variant: $name"; exit 1; }; done
    if [ "$MODE" = train ] && [ "${FORCE:-0}" != 1 ]; then
        check || { echo "Not launching: fix the failed tests first (FORCE=1 overrides)."; exit 1; }
    fi
    export ARPL_STAGE_FROM=${ARPL_STAGE_FROM-$WM/data/drone_v1/packed/train}   # copy it to the node's disk; "" turns this off
    QUEUED=$( { squeue -u "$USER" -h -o %j 2>/dev/null || true; } )
    for name in $TRAIN; do
        run=drone_v1_$name
        cmd="--job-name=$run slurm/train.sbatch $run $EPOCHS $(overrides "$name")"
        if [ "$MODE" = list ]; then echo "sbatch $cmd"
        elif grep -qx "$run" <<< "$QUEUED"; then echo "$run: already in the queue, skipped"
        else echo "$run: job $(sbatch --parsable $cmd)"; fi
    done
    ;;
*) echo "unknown mode $MODE"; exit 1;;
esac
