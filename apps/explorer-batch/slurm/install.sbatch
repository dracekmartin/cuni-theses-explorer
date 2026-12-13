#!/bin/bash
# Installs uv, Python, the batch tools with torch for CUDA 12.6 and the models with
# reference outputs into /work/$USER/explorer. It runs in ffa-short, whose nodes r43 and
# c67t02 reached PyPI, the index of PyTorch and Hugging Face, while a GPU node may not.
# Submit it from the root of the copy of the repository: sbatch runs a copy of this
# script, and only the folder of the submission leads back to the repository.
#
#SBATCH --job-name=explorer-install
#SBATCH --account=ksiprj
#SBATCH --partition=ffa-short
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/work/%u/explorer/logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
. apps/explorer-batch/slurm/env.sh

# The version on the computer of the maintainer, within the range that pyproject.toml
# requires.
uv_version=0.13.7
if [ "$(uv --version 2>/dev/null | cut -d' ' -f2)" != "$uv_version" ]; then
  curl -LsSf "https://astral.sh/uv/$uv_version/install.sh" | sh
fi

# The wheels of the CUDA libraries have hundreds of MB, and uv downloads several at once.
# On 2026-12-01 one of them stalled for longer than the default timeout of 30 s.
export UV_HTTP_TIMEOUT=300
uv sync --frozen --package explorer-batch --extra cu126
# A model that is already in the cache only loads.
uv run --frozen --no-sync python -m explorer_models_local.download
