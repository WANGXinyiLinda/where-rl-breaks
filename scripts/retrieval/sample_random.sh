#!/bin/bash
#SBATCH --job-name=sample_random
#SBATCH --output=logs/%x.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#
# Random-document sample from one local infini-gram index (mining/sample_random_docs.py).
# Env: INDEX (dolmino-mix-1124 | olmoe-mix-0924-nodclm | olmoe-mix-0924-dclm), OUT (dir under infini-gram-outputs/), NUM_DOCS, SEED.
set -e
export PYTHONUNBUFFERED=1
# Run from a shell with the Python environment of README.md ("Environment") activated; sbatch passes it to the job.
cd "${VERL_DIR:?source scripts/env.sh first}"
python mining/sample_random_docs.py --index "${INFINI_GRAM_INDEX_DIR}/${INDEX}" --out "infini-gram-outputs/${OUT}" \
  --num_docs "${NUM_DOCS:-250000}" --workers 8 --seed "${SEED:-0}"
