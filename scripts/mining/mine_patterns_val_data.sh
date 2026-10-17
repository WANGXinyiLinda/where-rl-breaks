#!/bin/bash
#SBATCH --job-name=mine_patterns_general_reasoner_zero_accuracy_after_grpo_qwen3_4b_base_n3_nodclm     # create a short name for your job
#SBATCH --output=logs/mine_patterns_general_reasoner_zero_accuracy_after_grpo_qwen3_4b_base_n3_nodclm.log
#SBATCH --nodes=1                # node count
#SBATCH --ntasks=1               # total number of tasks across all nodes
#SBATCH --cpus-per-task=1        # cpu-cores per task (>1 if multi-threaded tasks)
#SBATCH --mem-per-cpu=8G         # memory per cpu-core (4G is default)
#SBATCH --time=02:00:00          # total run time limit (HH:MM:SS)

set -e
# Unbuffered stdout/stderr so progress and logs appear immediately (avoids deadlocks with ThreadPool in batch)
export PYTHONUNBUFFERED=1

# Run from a shell with the Python environment of README.md ("Environment") activated; sbatch passes it to the job.

python mining/mine_patterns.py \
    --input_file checkpoints/general_reasoner/Qwen3-4B-Base_grpo_general_reasoner/global_step_85/actor/huggingface/rollouts_mmlu_10000.jsonl \
    --split train \
    --step 85 \
    --n_min 4 \
    --n_max 4 \
    --min_pattern_size 1 \
    --max_pattern_size 1 \
    --top_k_items 1000 \
    --min_support 0.001 \
    --top_m_merge 1000 \
    --filter_ngrams \
    --analyze_validation \
    --validation_k 1\
    --min_count 1 \
    --question_field input \
    --top_k 20 \
    --merge_similar \
    --similarity_threshold 0.9 \
    # --common_span_merge \
    # --remove_repetitions \
    # --min_repeat_count 3 \
    # --mask_question \
    # --mask_math \
    # --mask_code \
    # --semantic_merge \
    # --embedding_model all-MiniLM-L6-v2 \
    # --semantic_threshold 0.8 \
    # --semantic_method clustered \