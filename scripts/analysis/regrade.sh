#!/bin/bash
#SBATCH --job-name=regrade_simple_evals
#SBATCH --output=logs/%x.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
# Re-grade every saved simple-evals run (>=8 html reports in a dir) with the rule-based checker, 8 dirs in parallel.
set -e
# Run from a shell with the Python environment of README.md ("Environment") activated; sbatch passes it to the job.
cd "${VERL_DIR:?source scripts/env.sh first}"
{ echo ${MODEL_DIR}/Qwen3-4B-Base
  ls -d checkpoints/general_reasoner*/*/step_*_hf checkpoints/general_reasoner*/*/global_step_*/actor/huggingface \
        checkpoints/general_reasoner*/*/global_step_*/huggingface checkpoints/random_olmo-mix/*/global_step_*/huggingface \
        checkpoints/mix_gr*/*/global_step_*/huggingface 2>/dev/null; } | while read d; do [ "$(ls "$d"/*.html 2>/dev/null | wc -l)" -ge 8 ] && echo "$d"; done > logs/regrade_dirs.txt || true   # the loop's last test may fail; not an error
echo "$(wc -l < logs/regrade_dirs.txt) dirs"
xargs -a logs/regrade_dirs.txt -P 8 -I{} sh -c 'python -m evaluation.simple-evals.regrade_html "{}" 2>/dev/null | tail -1'
echo DONE
