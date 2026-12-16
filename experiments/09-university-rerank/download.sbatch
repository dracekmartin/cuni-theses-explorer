#!/bin/bash
# Puts bge-reranker-v2-m3 into the cache of Hugging Face in /work, for rerank.sbatch. It
# runs in ffa-short, as install.sbatch does, because the nodes tried there reached the
# internet (docs/cluster.md), while a GPU node may not. Submit it from the root of the copy
# of the repository:
#
#   sbatch -A ksiprj experiments/09-university-rerank/download.sbatch
#
#SBATCH --job-name=explorer-reranker-download
#SBATCH --account=ksiprj
#SBATCH --partition=ffa-short
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/work/%u/explorer/logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
. apps/explorer-batch/slurm/env.sh

# Loading the model downloads the files that rerank.sbatch loads, and no others.
python -c 'from sentence_transformers import CrossEncoder; CrossEncoder("BAAI/bge-reranker-v2-m3", device="cpu")'
