#!/bin/bash
#SBATCH --job-name=olmo_run_config
#SBATCH --output=logs/%x.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=8G
#SBATCH --gpus=4
#SBATCH --time=05:00:00
# Train one OLMo config: sbatch --job-name=<run> --time=<hh:mm:ss> run_config.sh configs/1B/replay/<name>.yaml
set -e
# Run from a shell with the Python environment of README.md ("Environment") activated; sbatch passes it to the job.
export WANDB_MODE=offline
cd "${OLMO_DIR:?source scripts/env.sh first}"
torchrun --master_port=$((29500 + RANDOM % 2000)) --nproc_per_node=4 train.py "$1"
