#!/bin/bash
#SBATCH --job-name=filter_windows
#SBATCH --output=logs/%x.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#
# Content-ablation corpora from an existing retrieval directory (mining/filter_windows.py).
# Env: SRC (retrieval dir name under infini-gram-outputs/), DST (output dir name), MODE (triggeronly | traversal).
set -e
export PYTHONUNBUFFERED=1
cd "${VERL_DIR:?source scripts/env.sh first}"
  python mining/filter_windows.py --src "infini-gram-outputs/${SRC}" --dst "infini-gram-outputs/${DST}" --mode "${MODE}" --workers 8
