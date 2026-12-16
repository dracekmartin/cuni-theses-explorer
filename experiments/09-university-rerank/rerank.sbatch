#!/bin/bash
# Runs search_rerank.py on one GPU: the exact search over the vectors of a run folder, then
# the cross-encoder over the 50 best chunks of each query. download.sbatch puts the model
# into the cache first. Submit it from the root of the copy of the repository:
#
#   sbatch -A ksiprj experiments/09-university-rerank/rerank.sbatch <run folder> <work folder>
#
# The node uk-g6-06 stays out, because on 2026-12-13 one of its GPUs needed a reset and
# looked free to SLURM (docs/cluster.md).
#
#SBATCH --job-name=explorer-rerank
#SBATCH --account=ksiprj
#SBATCH --partition=gpu-ffa-long,gpu-ffa
#SBATCH --gres=gpu:L40:1
#SBATCH --exclude=mff-a2-19,uk-g6-06
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/work/%u/explorer/logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
. apps/explorer-batch/slurm/env.sh
export HF_HUB_OFFLINE=1

nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
python experiments/09-university-rerank/search_rerank.py "$1" "$2"
