#!/bin/bash
#SBATCH --job-name=tokenize_gsm8k_zero_accuracy_after_grpo_olmo2_1b_base_n5_35MT     # create a short name for your job
#SBATCH --output=logs/tokenize_gsm8k_zero_accuracy_after_grpo_olmo2_1b_base_n5_35MT.log
#SBATCH --nodes=1                # node count
#SBATCH --ntasks=1               # total number of tasks across all nodes
#SBATCH --cpus-per-task=8        # cpu-cores per task (>1 if multi-threaded tasks)
#SBATCH --mem-per-cpu=8G         # memory per cpu-core (4G is default)
#SBATCH --time=12:00:00          # total run time limit (HH:MM:SS)

# Parse command line arguments
# DATASET=${1:-"general_reasoner_zero_accuracy_after_grpo_qwen3_4b_base_n5"}
DATASET=${1:-"gsm8k_zero_accuracy_after_grpo_olmo2_1b_base_n5"}

# Add debugging environment variables
export HYDRA_FULL_ERROR=1
export VERL_LOGGING_LEVEL=DEBUG

INFINI_GRAM_BASE=${INFINI_GRAM_BASE:-"infini-gram-outputs/${DATASET}"}
# Multiple index search-result roots; n-gram subfolders with the same name are merged at tokenization.
if [ ${#DATA_DIRS[@]} -eq 0 ]; then
  export DATA_DIRS=(
    "${INFINI_GRAM_BASE}/.._infini-gram_index_dolmino-mix-1124"
    "${INFINI_GRAM_BASE}/.._infini-gram_index_olmoe-mix-0924-nodclm"
    "${INFINI_GRAM_BASE}/.._infini-gram_index_olmoe-mix-0924-dclm"
  )
fi

# export DATA_DIRS=(
#     "infini-gram-outputs/general_reasoner_zero_accuracy_after_grpo_qwen3_4b_base_n3/.._infini-gram_index_dolmino-mix-1124"
#     "infini-gram-outputs/general_reasoner_zero_accuracy_after_grpo_qwen3_4b_base_n3/.._infini-gram_index_olmoe-mix-0924-nodclm"
#     "infini-gram-outputs/general_reasoner_zero_accuracy_after_grpo_qwen3_4b_base_n3/.._infini-gram_index_olmoe-mix-0924-dclm"
#     "infini-gram-outputs/general_reasoner_zero_accuracy_after_grpo_qwen3_4b_base_n5/.._infini-gram_index_dolmino-mix-1124"
#     "infini-gram-outputs/general_reasoner_zero_accuracy_after_grpo_qwen3_4b_base_n5/.._infini-gram_index_olmoe-mix-0924-nodclm"
#     "infini-gram-outputs/general_reasoner_zero_accuracy_after_grpo_qwen3_4b_base_n5/.._infini-gram_index_olmoe-mix-0924-dclm"
# )
export MODEL_DIR=${MODEL_DIR:?source scripts/env.sh first}
export MODEL_NAME=${MODEL_NAME:-"OLMo-2-0425-1B-Base"}
# MODEL_PATH: local HF directory or Hugging Face model id; defaults to ${MODEL_DIR}/${MODEL_NAME}
export MODEL_PATH=${MODEL_PATH:-"${MODEL_DIR}/${MODEL_NAME}"}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-"${MODEL_NAME}_pretrain_${DATASET}"}
export EPOCHS=1
export GPUS=1

# Quick smoke test on login node (3 smallest subfolders, ~10s):
#   RUN_PREPROCESS=1 TOKEN_BUDGET=1536 python scripts/preprocess_pretrain_tokens.py \
#     ... --max_subfolders 3 --max_length 512 --tokenization_batch_size 20
# Step 1 (run once): preprocess with balanced subfolder token budget.
# Step 2 (training): point TOKENIZED_DIR at the output and skip upfront tokenization.
export TOKEN_BUDGET=${TOKEN_BUDGET:-35000000}  # 1B trainable tokens total, split evenly across query subfolders
export MIN_DOCUMENTS=${MIN_DOCUMENTS:-1000}  # drop n-gram subfolders with fewer text rows than this
export MAX_UPSAMPLE_REPEAT_RATIO=${MAX_UPSAMPLE_REPEAT_RATIO:-1.0}  # max repeats = ratio * unique sequences per n-gram; surplus goes to high-token n-grams
export TOKENIZED_DIR=${TOKENIZED_DIR:-"tokenized/${DATASET}/merged_indexes_balanced/${TOKEN_BUDGET}"}

# Use one file for val to avoid long args
export TEST_FILE=$(find "${DATA_DIRS[@]}" -name "*.parquet" | head -n 1)

echo "Using dataset: $DATASET"
echo "Train data dirs (${#DATA_DIRS[@]} roots, merged by n-gram subfolder):"
for d in "${DATA_DIRS[@]}"; do echo "  - $d"; done
echo "Tokenized dir: $TOKENIZED_DIR"
echo "Token budget: $TOKEN_BUDGET"
echo "Min documents per n-gram: $MIN_DOCUMENTS"
echo "Max upsample repeat ratio: $MAX_UPSAMPLE_REPEAT_RATIO"
echo "Val file: $TEST_FILE"

echo "Running offline tokenization with balanced subfolder sampling..."
# Parquet files are processed in DATA_DIRS order; within each root, files and documents
# are uniformly shuffled before tokenization/reservoir sampling.
env PYTHONPATH="$(pwd)" python scripts/preprocess_pretrain_tokens.py \
    --input_dir "${DATA_DIRS[@]}" \
    --output_dir "${TOKENIZED_DIR}" \
    --tokenizer_path "${MODEL_PATH}" \
    --max_length 4096 \
    --text_key text \
    --token_budget "${TOKEN_BUDGET}" \
    --min_documents "${MIN_DOCUMENTS}" \
    --max_upsample_repeat_ratio "${MAX_UPSAMPLE_REPEAT_RATIO}" \
    --balance_subfolders \
    --tokenization_batch_size 1000 \
    --shard_size 1024 \
    --seed 42
