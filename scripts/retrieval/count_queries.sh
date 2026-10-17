#!/bin/bash
#SBATCH --job-name=count_queries
#SBATCH --output=logs/%x.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#
# Frequency of failure vs. high-accuracy n-grams in the local infini-gram indexes (Appendix app:freq).
set -e
export PYTHONUNBUFFERED=1
# Run from a shell with the Python environment of README.md ("Environment") activated; sbatch passes it to the job.
cd "${VERL_DIR:?source scripts/env.sh first}"
mkdir -p mining/counts
for idx in dolmino-mix-1124 olmoe-mix-0924-nodclm; do
  python mining/count_queries.py --index "${INFINI_GRAM_INDEX_DIR}/${idx}" \
    --lists gsm8k_failure=data/queries/queries_gsm8k_zero_accuracy_after_grpo_olmo2_1b_base_n5.txt \
            gsm8k_high_acc=data/queries/queries_gsm8k_high_acc.txt \
            multi_failure=data/queries/queries_multi_weighted_zero_accuracy_after_grpo_olmo2_1b_base_n4.txt \
            multi_high_acc=data/queries/queries_multi_high_acc.txt \
    --out "data/counts/${idx}.json"
done
