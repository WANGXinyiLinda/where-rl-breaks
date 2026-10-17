#!/bin/bash
#SBATCH --job-name=generate_rollouts_mmlu_10000_Qwen3-4B-Base_grpo_general_reasoner     # create a short name for your job
#SBATCH --output=logs/generate_rollouts_mmlu_10000_Qwen3-4B-Base_grpo_general_reasoner.log
#SBATCH --nodes=1                # node count
#SBATCH --ntasks=1               # total number of tasks across all nodes
#SBATCH --cpus-per-task=4        # cpu-cores per task (>1 if multi-threaded tasks)
#SBATCH --mem-per-cpu=8G         # memory per cpu-core (4G is default)
#SBATCH --gpus=1                 # number of gpus per node
#SBATCH --time=24:00:00          # total run time limit (HH:MM:SS)

set -e
# Unbuffered stdout/stderr so progress and logs appear immediately (avoids deadlocks with ThreadPool in batch)
export PYTHONUNBUFFERED=1

# Run from a shell with the Python environment of README.md ("Environment") activated; sbatch passes it to the job.

# Avoid FlashInfer JIT build (curand.h missing on some CUDA installs); use PyTorch sampler
export VLLM_USE_FLASHINFER_SAMPLER=0

python mining/generate_rollouts.py \
  --model_path checkpoints/general_reasoner/Qwen3-4B-Base_grpo_general_reasoner/global_step_85/actor/huggingface \
  --dataset cais/mmlu \
  --split train \
  --k 32 \
  --output checkpoints/general_reasoner/Qwen3-4B-Base_grpo_general_reasoner/global_step_85/actor/huggingface/rollouts_mmlu_10000.jsonl \
  --max_samples 10000 \
  --local_files_only \
  # --use_gpt_verifier
  # --dataset rasbt/math_full_minus_math500 \
  # --dataset openai/gsm8k \
  # --dataset cais/mmlu \