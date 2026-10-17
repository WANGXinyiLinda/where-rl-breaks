#!/bin/bash
#SBATCH --job-name=shards_to_olmo_random
#SBATCH --output=logs/%x.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
set -e
cd "${VERL_DIR:?source scripts/env.sh first}"
env PYTHONPATH="$(pwd)" \
  python mining/shards_to_olmo_npy.py --tokenized tokenized/random_olmomix_1B_olmo2/merged_indexes_balanced/1000000000 \
  --out ${OLMO_DIR}/data/random_olmomix --tokens_per_file 100000000
