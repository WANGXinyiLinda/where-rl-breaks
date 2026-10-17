#!/bin/bash
#SBATCH --job-name=Olmo2-1B-Base_pretrain_gsm8k_zero_accuracy_after_grpo_olmo2_1b_base_n4_1BT    # create a short name for your job
#SBATCH --output=logs/Olmo2-1B-Base_pretrain_gsm8k_zero_accuracy_after_grpo_olmo2_1b_base_n4_1BT.log
#SBATCH --nodes=1                # node count
#SBATCH --ntasks=1               # total number of tasks across all nodes
#SBATCH --cpus-per-task=8        # cpu-cores per task (>1 if multi-threaded tasks)
#SBATCH --mem-per-cpu=8G         # memory per cpu-core (4G is default)
#SBATCH --gpus=1                 # number of gpus per node
#SBATCH --time=15:00:00          # total run time limit (HH:MM:SS)

# Parse command line arguments (must match DATASET used in scripts/cpt/tokenize.sh)
DATASET=${1:-"gsm8k_zero_accuracy_after_grpo_olmo2_1b_base_n5"}

# Quick smoke test on login node (3 smallest subfolders, ~10s):
#   RUN_PREPROCESS=1 TOKEN_BUDGET=1536 python scripts/preprocess_pretrain_tokens.py \
#     ... --max_subfolders 3 --max_length 512 --tokenization_batch_size 20
# Step 1 (run once): preprocess with balanced subfolder token budget.
# Step 2 (training): point TOKENIZED_DIR at the output and skip upfront tokenization.

# Add debugging environment variables
export HYDRA_FULL_ERROR=1
export VERL_LOGGING_LEVEL=DEBUG

export INFINI_GRAM_BASE=${INFINI_GRAM_BASE:-"infini-gram-outputs/${DATASET}"}
export DATA_DIRS=(
  "${INFINI_GRAM_BASE}/.._infini-gram_index_dolmino-mix-1124"
  "${INFINI_GRAM_BASE}/.._infini-gram_index_olmoe-mix-0924-nodclm"
  "${INFINI_GRAM_BASE}/.._infini-gram_index_olmoe-mix-0924-dclm"
)
# export DATA_DIRS=(
#     "infini-gram-outputs/general_reasoner_zero_accuracy_after_grpo_qwen3_4b_base_n3/.._infini-gram_index_dolmino-mix-1124"
#     "infini-gram-outputs/general_reasoner_zero_accuracy_after_grpo_qwen3_4b_base_n3/.._infini-gram_index_olmoe-mix-0924-nodclm"
#     "infini-gram-outputs/general_reasoner_zero_accuracy_after_grpo_qwen3_4b_base_n3/.._infini-gram_index_olmoe-mix-0924-dclm"
#     "infini-gram-outputs/general_reasoner_zero_accuracy_after_grpo_qwen3_4b_base_n5/.._infini-gram_index_dolmino-mix-1124"
#     "infini-gram-outputs/general_reasoner_zero_accuracy_after_grpo_qwen3_4b_base_n5/.._infini-gram_index_olmoe-mix-0924-nodclm"
#     "infini-gram-outputs/general_reasoner_zero_accuracy_after_grpo_qwen3_4b_base_n5/.._infini-gram_index_olmoe-mix-0924-dclm"
# )

export TOKEN_BUDGET=${TOKEN_BUDGET:-1000000000}  # 1B trainable tokens total, split evenly across query subfolders
export TOKENIZED_DIR=${TOKENIZED_DIR:-"tokenized/${DATASET}/merged_indexes_balanced/${TOKEN_BUDGET}"}
export MODEL_DIR=${MODEL_DIR:?source scripts/env.sh first}
export MODEL_NAME=${MODEL_NAME:-"OLMo-2-0425-1B-Base"}
# MODEL_PATH: local HF directory or Hugging Face model id; defaults to ${MODEL_DIR}/${MODEL_NAME}
export MODEL_PATH=${MODEL_PATH:-"${MODEL_DIR}/${MODEL_NAME}"}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-"${MODEL_NAME}_pretrain_${TOKEN_BUDGET}"}
export EPOCHS=1
# Use all GPUs allocated by Slurm; default to 4 for local/interactive runs.
export GPUS=${SLURM_GPUS_ON_NODE:-${SLURM_GPUS_PER_NODE:-1}}

# Pick a parquet large enough for val packing (skip tiny dedup shards)
TEST_FILE=$(find "${DATA_DIRS[@]}" -name "*.parquet" -size +1M | head -n 1)
if [ -z "$TEST_FILE" ]; then
  echo "ERROR: No suitable val parquet found (need file >1MB)"
  exit 1
fi

# Hydra list overrides require quoted paths (slashes break unquoted list elements).
TRAIN_FILES=""
for i in "${!DATA_DIRS[@]}"; do
  if [ "$i" -eq 0 ]; then
    TRAIN_FILES="\"${DATA_DIRS[$i]}\""
  else
    TRAIN_FILES="${TRAIN_FILES}, \"${DATA_DIRS[$i]}\""
  fi
done

echo "Using dataset: $DATASET"
echo "Train data dirs: ${DATA_DIRS[@]}"
echo "Tokenized dir: $TOKENIZED_DIR"
echo "Token budget: $TOKEN_BUDGET"
echo "GPUs: $GPUS"
echo "Val file: $TEST_FILE"

MANIFEST="${TOKENIZED_DIR}/manifest.json"
if [ ! -f "${MANIFEST}" ]; then
  echo "ERROR: Tokenized manifest not found: ${MANIFEST}"
  echo "Run tokenization first: sbatch scripts/cpt/tokenize.sh ${DATASET}"
  exit 1
fi

    torchrun --standalone --nnodes=1 --nproc_per_node=${GPUS} \
    -m verl.trainer.fsdp_sft_trainer \
    data.train_files="[${TRAIN_FILES}]" \
    data.val_files="[\"${TEST_FILE}\"]" \
    data.custom_cls.name=PretrainDataset \
    data.tokenized_dir="${TOKENIZED_DIR}" \
    data.text_key=text \
    data.max_length=4096 \
    data.train_batch_size=512 \
    data.micro_batch_size_per_gpu=2 \
    data.max_num_val_data=64 \
    data.shuffle=False \
    optim.lr=5e-5 \
    model.partial_pretrain=${MODEL_PATH} \
    trainer.project_name=${DATASET} \
    trainer.experiment_name=${EXPERIMENT_NAME} \
    trainer.total_epochs=${EPOCHS} \
    trainer.logger='["console","wandb"]' \
    trainer.save_freq=10 \
    trainer.test_freq=10 \
    trainer.n_gpus_per_node=${GPUS} \
    trainer.nnodes=1 \
