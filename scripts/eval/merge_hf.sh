#!/bin/bash
#SBATCH --job-name=merge_hf
#SBATCH --output=logs/%x.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#
# Merge verl FSDP actor shards into a HuggingFace export.
# Env: ACTOR_DIR (…/global_step_N/actor). Writes ${ACTOR_DIR}/huggingface.
set -e
cd "${VERL_DIR:?source scripts/env.sh first}"
if [ -z "${ACTOR_DIR:-}" ] || [ ! -d "$ACTOR_DIR" ]; then echo "ERROR: ACTOR_DIR not found: '${ACTOR_DIR:-}'"; exit 1; fi
if ls "$ACTOR_DIR"/huggingface/*.safetensors >/dev/null 2>&1; then echo "HF export already present in $ACTOR_DIR/huggingface"; exit 0; fi
    python -m verl.model_merger merge --backend fsdp --local_dir "$ACTOR_DIR" --target_dir "$ACTOR_DIR/huggingface"
ls -la "$ACTOR_DIR/huggingface"
