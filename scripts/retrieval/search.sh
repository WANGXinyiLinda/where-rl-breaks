#!/bin/bash
#SBATCH --job-name=search_infini_gram
#SBATCH --output=logs/%x.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --time=40:00:00
#
# Retrieve documents for a list of queries from one local infini-gram index (mining/search.py).
# Env: QUERIES_FILE (one query per line), INDEX (dolmino-mix-1124 | olmoe-mix-0924-nodclm | olmoe-mix-0924-dclm),
#      OUT (output dir name under infini-gram-outputs/, e.g. gsm8k_high_accuracy_after_grpo_olmo2_1b_base_n5).
set -e
export PYTHONUNBUFFERED=1
# Run from a shell with the Python environment of README.md ("Environment") activated; sbatch passes it to the job.
cd "${VERL_DIR:?source scripts/env.sh first}"
mapfile -t Q < "$QUERIES_FILE"
echo "${#Q[@]} queries from $QUERIES_FILE -> infini-gram-outputs/$OUT on index $INDEX"
python mining/search.py -q "${Q[@]}" -i "${INFINI_GRAM_INDEX_DIR}/${INDEX}" -o "infini-gram-outputs/${OUT}" -w 8
