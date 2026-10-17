#!/bin/bash
#SBATCH --job-name=OLMo-2-0425-1B-Base_pretrain_1BT_0704_grpo_gsm8k     # create a short name for your job
#SBATCH --output=logs/OLMo-2-0425-1B-Base_pretrain_1BT_0704_grpo_gsm8k.log
#SBATCH --nodes=1                # node count
#SBATCH --ntasks=1               # total number of tasks across all nodes
#SBATCH --cpus-per-task=32       # cpu-cores per task (>1 if multi-threaded tasks)
#SBATCH --mem-per-cpu=8G         # memory per cpu-core (4G is default)
#SBATCH --gpus=4                 # number of gpus per node
#SBATCH --time=24:00:00          # total run time limit (HH:MM:SS)

# Parse command line arguments
DATASET=${1:-"gsm8k"}  # Default to "triviaqa_new" if no argument provided

# Add debugging environment variables
export HYDRA_FULL_ERROR=1
export VERL_LOGGING_LEVEL=DEBUG
export DATA_DIR=${DATA_DIR:?source scripts/env.sh first}
export MODEL_PATH=${MODEL_PATH:-"checkpoints/gsm8k_zero_accuracy_after_grpo_olmo2_1b_base_n5/OLMo-2-0425-1B-Base_pretrain_1000000000/global_step_476/huggingface"}
if [ -n "${MODEL_GLOB:-}" ]; then MODEL_PATH=$(ls -d ${MODEL_GLOB} 2>/dev/null | sort -V | tail -1); fi   # newest match of a glob
export MODEL_NAME=${MODEL_NAME:-"OLMo-2-0425-1B-Base_pretrain_100MT_0704"}

# Set dataset files based on argument
if [ "$DATASET" = "gsm8k" ]; then
    export TRAIN_FILE=${TRAIN_FILE:-"${DATA_DIR}/gsm8k/train.parquet"}
    export TEST_FILE=${TEST_FILE:-"${DATA_DIR}/gsm8k/test.parquet"}
    export EXPERIMENT_NAME="${MODEL_NAME}_grpo_gsm8k"
    export EPOCHS=15
elif [ "$DATASET" = "social_iqa" ]; then
    export TRAIN_FILE=${TRAIN_FILE:-"${DATA_DIR}/social_iqa/train.parquet"}
    export TEST_FILE=${TEST_FILE:-"${DATA_DIR}/social_iqa/test.parquet"}
    export EXPERIMENT_NAME="${MODEL_NAME}_grpo_social_iqa"
    export EPOCHS=3
elif [ "$DATASET" = "triviaqa_new" ]; then
    export TRAIN_FILE=${TRAIN_FILE:-"${DATA_DIR}/triviaqa_new/train.parquet"}
    export TEST_FILE=${TEST_FILE:-"${DATA_DIR}/triviaqa_new/test_1000.parquet"}
    export EXPERIMENT_NAME="${MODEL_NAME}_grpo_triviaqa_new"
    export EPOCHS=1
elif [ "$DATASET" = "mmlu" ]; then
    export TRAIN_FILE=${TRAIN_FILE:-"${DATA_DIR}/mmlu_processed/train.parquet"}
    export TEST_FILE=${TEST_FILE:-"${DATA_DIR}/mmlu_processed/validation.parquet"}
    export EXPERIMENT_NAME="${MODEL_NAME}_grpo_mmlu"
    export EPOCHS=1
elif [ "$DATASET" = "multi_weighted" ]; then
    # Number of times to repeat each dataset (one value per path below; edit to tune the mix)
    MULTI_REPEATS=(8 1 1 2)  # gsm8k, mmlu, triviaqa_new, social_iqa
    MULTI_TRAIN_PATHS=(
        "${DATA_DIR}/gsm8k/train.parquet"
        "${DATA_DIR}/mmlu_processed/train.parquet"
        "${DATA_DIR}/triviaqa_new/train.parquet"
        "${DATA_DIR}/social_iqa/train.parquet"
    )
    TRAIN_PARTS=()
    for idx in "${!MULTI_TRAIN_PATHS[@]}"; do
        path="${MULTI_TRAIN_PATHS[idx]}"
        repeat="${MULTI_REPEATS[idx]:-1}"
        for ((i=0; i<repeat; i++)); do
            TRAIN_PARTS+=("'${path}'")
        done
    done
    _built_train_file="[$(IFS=,; echo "${TRAIN_PARTS[*]}")]"
    export TRAIN_FILE=${TRAIN_FILE:-"${_built_train_file}"}
    export TEST_FILE=${TEST_FILE:-"['${DATA_DIR}/gsm8k/test.parquet','${DATA_DIR}/mmlu_processed/validation.parquet','${DATA_DIR}/triviaqa_new/test_1000.parquet','${DATA_DIR}/social_iqa/test.parquet']"}
    export EXPERIMENT_NAME="${MODEL_NAME}_grpo_multi_weighted"
    export EPOCHS=1
else
    echo "Error: Invalid dataset argument. Use 'gsm8k' or 'social_iqa' or 'triviaqa_new' or 'mmlu' or 'multi_weighted'"
    echo "Usage: $0 [gsm8k|social_iqa|triviaqa_new|mmlu|multi_weighted]"
    exit 1
fi

echo "Using dataset: $DATASET"
[ "$DATASET" = "multi_weighted" ] && echo "Multi repeats per dataset: ${MULTI_REPEATS[*]}"
echo "Train file: $TRAIN_FILE"
echo "Test file: $TEST_FILE"

    python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=${TRAIN_FILE} \
    data.val_files=${TEST_FILE} \
    data.train_batch_size=512 \
    data.max_prompt_length=1024 \
    data.max_response_length=1024 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=${MODEL_PATH} \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=128 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.model.enable_gradient_checkpointing=False \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.n=5 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.strategy=fsdp2 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192 \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=8192 \
    algorithm.use_kl_in_reward=False \
    trainer.project_name=${DATASET} \
    trainer.experiment_name=${EXPERIMENT_NAME} \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.save_freq=10 \
    trainer.test_freq=10 \
    trainer.total_epochs=${EPOCHS} \
    trainer.resume_mode=auto \
    trainer.max_actor_ckpt_to_keep=1 \
    trainer.log_val_generations=5000 \
    # actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    # actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    # actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
    # actor_rollout_ref.rollout.val_kwargs.n=10