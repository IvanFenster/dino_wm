# [ARPL-WM] Copy a dataset folder to the compute node's own disk, so that training doesn't wait for scratch.
# Sourced by slurm/train.sbatch when ARPL_STAGE_FROM is set (slurm/drone_encoders.sh sets it for the drone runs).
# Why: the loaders read a few random frames from ~1000 files. From scratch that gave 1.1 it/s and an idle GPU.
# Jobs of the same user on the same node share one copy: the first one makes it, the last one to end deletes it.
# A shared file lock marks the copy as in use. The kernel drops it even if a job is killed, so nothing gets stuck.
# On any problem it returns 1 and the job reads from scratch as before.
# Sets ARPL_STAGE_DIR, which datasets/drone_dset.py uses for the frames. Settings: ARPL_STAGE_ROOT (/tmp/arpl_$USER).

_arpl_copy() {  # _arpl_copy <from> <to>: parallel copy, checked by file count and total size
    local from=$1 to=$2 need free t0=$SECONDS
    size() { find "$1" -type f ! -name .complete -printf '%s\n' | awk '{n++; s+=$1} END {printf "%d files %.0f bytes\n", n, s}'; }
    local want; want=$(size "$from")
    need=$(awk '{print int($3/1024*1.1)}' <<< "$want")
    rm -rf "$to"; mkdir -p "$to" || return 1
    free=$(df --output=avail -k "$to" | tail -1)
    if [ "$free" -lt "$need" ]; then echo "[ARPL-WM] stage: not enough space ($free KB free, $need KB needed)"; return 1; fi
    (cd "$from" && find . -type f -print0 | timeout 60m xargs -0 -n 8 -P 16 cp --parents -t "$to") || return 1
    [ "$(size "$to")" = "$want" ] || { echo "[ARPL-WM] stage: the copy is incomplete"; return 1; }
    touch "$to/.complete"
    echo "[ARPL-WM] stage: copied $want in $((SECONDS - t0)) s"
}

arpl_stage() {
    local root=${ARPL_STAGE_ROOT:-/tmp/arpl_$USER}
    local dir=$root/${ARPL_STAGE_FROM//\//_}
    mkdir -p "$root" && exec 9> "$dir.lock" || return 1
    while true; do
        flock -s 9                                # shared: this job uses the copy
        [ -f "$dir/.complete" ] && break
        flock -u 9; flock -x 9                    # exclusive: only one job copies, the others wait here
        if [ ! -f "$dir/.complete" ] && ! _arpl_copy "$ARPL_STAGE_FROM" "$dir"; then
            rm -rf "$dir"; exec 9>&-; return 1
        fi
        flock -u 9
    done
    export ARPL_STAGE_DIR=$dir
    trap 'flock -xn 9 && rm -rf "$ARPL_STAGE_DIR"' EXIT   # only if no other job uses it
    echo "[ARPL-WM] stage: reading frames from $dir"
}
