#!/bin/bash
# Checks that BGE-M3 on the GPU of a node gives its reference outputs, before the first
# real job there. Submit it from the root of the copy of the repository and name the GPU,
# for an L40S by its node:
#
#   sbatch -A ksiprj --gres=gpu:L40:1 -w uk-g6-05 apps/explorer-batch/slurm/check-gpu.sbatch
#
#SBATCH --job-name=explorer-check-gpu
#SBATCH --account=ksiprj
#SBATCH --partition=gpu-ffa
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/work/%u/explorer/logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
. apps/explorer-batch/slurm/env.sh
# A GPU node may not reach the internet. install.sbatch has put the model into the cache.
export HF_HUB_OFFLINE=1

nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
uv run --frozen --no-sync --offline python - <<'EOF'
import torch

from explorer_models_local import bge_m3

# build raises ConfigurationError when a vector has a cosine below 0.999 with the stored
# one.
bge_m3.build(bge_m3.BgeM3Params(device="cuda"))
versions = f"torch {torch.__version__}, CUDA {torch.version.cuda}"
print(f"{versions}: {bge_m3.NAME} gives its reference outputs")
EOF
