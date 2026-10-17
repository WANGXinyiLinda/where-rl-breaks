#!/bin/bash
#SBATCH --job-name=rescore_files
#SBATCH --output=logs/%x.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
# Rule-grade (RuleEqualityChecker, as in the benchmark tables) the pass@k rollout files given in FILES (space-separated); writes *.rescored.jsonl.
cd "${VERL_DIR:?source scripts/env.sh first}"
# Run from a shell with the Python environment of README.md ("Environment") activated; sbatch passes it to the job.
for f in $FILES; do [ -s "$f" ] || echo "MISSING $f"; done
python mining/rescore_rollouts.py $(for f in $FILES; do [ -s "$f" ] && echo $f; done)
echo DONE
