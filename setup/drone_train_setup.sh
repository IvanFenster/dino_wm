#!/bin/bash
# [ARPL-WM] One-time Savio setup of the environment that trains on the drone data. Safe to rerun.
# Run it on a compute node, not on the login node, from the repo root:
#   srun -A fc_auto -p savio4_gpu --qos=a5k_gpu4_normal --gres=gpu:A5000:1 -c 4 -t 01:00:00 bash setup/drone_train_setup.sh
# Steps: conda env dino_train on scratch, DeFM code, DINOv2 and DeFM weights, a check of both encoders on the GPU.
# Three environments, don't mix them up: drone_env (Python 3.11) runs the Genesis simulator, dino_train (3.9) trains on
# its data, dino_wm (3.9, setup/savio_setup.sh) also has the simulators of the original DINO-WM tasks.
set -eo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SCRATCH=${ARPL_SCRATCH:-/global/scratch/users/$USER}
export ARPL_CONDA_ENV=${DRONE_TRAIN_ENV:-$SCRATCH/conda/dino_train}   # not the env a shell may already point to
source "$REPO/slurm/env.sh"
echo "[ARPL-WM] repo $REPO | work dir $WM | conda env $ARPL_CONDA_ENV"

echo "--- 1/4 packages"
if [ ! -x "$ARPL_CONDA_ENV/bin/python" ]; then
    CONDA_PKGS_DIRS=$SCRATCH/conda/pkgs conda create -y -q -p "$ARPL_CONDA_ENV" -c conda-forge --override-channels python=3.9 pip
fi
eval "$(conda shell.bash hook)"
conda activate "$ARPL_CONDA_ENV"
export PYTHONNOUSERSITE=1      # ignore packages in ~/.local
PIP_CACHE_DIR=$SCRATCH/pip_cache python -m pip install -q -r "$REPO/setup/drone_train_requirements.txt"

echo "--- 2/4 DeFM code"
[ -d "$WM/src/defm" ] || git clone -q https://github.com/leggedrobotics/defm.git "$WM/src/defm"
export PYTHONPATH=$WM/src/defm:${PYTHONPATH:-}

echo "--- 3/4 weights"
python "$REPO/scripts/fetch_dinov2_weights.py" "$WM/cache/dinov2_vits14_pretrain.pth"
python -c "from huggingface_hub import hf_hub_download as d; print('DeFM weights ready:', d('leggedrobotics/defm', 'defm_vit_s14.pth'))"

echo "--- 4/4 both encoders on the GPU"
cd "$REPO"
python - <<'PY'
import torch
from models.defm import DinoDeFMEncoder
assert torch.cuda.is_available(), "no GPU visible to PyTorch"
enc = DinoDeFMEncoder().cuda().eval()
with torch.no_grad():
    z = enc(torch.randn(2, 3, 196, 196).cuda(), (torch.rand(2, 1, 224, 224) * 10).cuda())
assert z.shape == (2, 196, 768) and z.isfinite().all(), z.shape
print("encoders ok on", torch.cuda.get_device_name(0), "| torch", torch.__version__)
PY
touch "$ARPL_CONDA_ENV/.drone_train_ready"     # slurm/drone_encoders.sh checks for this file
echo "[ARPL-WM] SETUP DONE. Next: bash slurm/drone_encoders.sh smoke"
