#!/bin/bash
#SBATCH --job-name=grpo_olmo2_1b_seed
#SBATCH --output=logs/%x.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=8G
#SBATCH --gpus=4
#SBATCH --time=06:00:00
#
# GRPO on Olmo2-1B-sized models with an explicit data seed.
# Env: MODEL_PATH (HF model dir) or MODEL_GLOB (glob resolved at run time, last match by version sort),
#      MODEL_NAME (experiment prefix), SEED (data.seed; original runs used 1), DATASET arg ($1).
# Writes checkpoints/${DATASET}/${MODEL_NAME}_grpo_${DATASET}.

cd "${VERL_DIR:?source scripts/env.sh first}"
DATASET=${1:-"gsm8k"}
SEED=${SEED:-1}
export HYDRA_FULL_ERROR=1
export VERL_LOGGING_LEVEL=DEBUG
export DATA_DIR=${DATA_DIR:?source scripts/env.sh first}
if [ -n "${MODEL_GLOB:-}" ]; then
    MODEL_PATH=$(ls -d ${MODEL_GLOB} 2>/dev/null | sort -V | tail -1)
fi
if [ -z "${MODEL_PATH:-}" ]; then
    echo "ERROR: MODEL_PATH unset (MODEL_GLOB='${MODEL_GLOB:-}' matched nothing)"; exit 1
fi
if [ -z "${MODEL_NAME:-}" ]; then echo "ERROR: MODEL_NAME unset"; exit 1; fi
export MODEL_PATH MODEL_NAME

if [ "$DATASET" = "gsm8k" ]; then
    export TRAIN_FILE="${DATA_DIR}/gsm8k/train.parquet"
    export TEST_FILE="${DATA_DIR}/gsm8k/test.parquet"
    export EPOCHS=15
elif [ "$DATASET" = "multi_weighted" ]; then
    MULTI_REPEATS=(8 1 1 2)  # gsm8k, mmlu, triviaqa_new, social_iqa
    MULTI_TRAIN_PATHS=(
        "${DATA_DIR}/gsm8k/train.parquet"
        "${DATA_DIR}/mmlu_processed/train.parquet"
        "${DATA_DIR}/triviaqa_new/train.parquet"
        "${DATA_DIR}/social_iqa/train.parquet"
    )
    TRAIN_PARTS=()
    for idx in "${!MULTI_TRAIN_PATHS[@]}"; do
        for ((i=0; i<${MULTI_REPEATS[idx]}; i++)); do TRAIN_PARTS+=("'${MULTI_TRAIN_PATHS[idx]}'"); done
    done
    export TRAIN_FILE="[$(IFS=,; echo "${TRAIN_PARTS[*]}")]"
    export TEST_FILE="['${DATA_DIR}/gsm8k/test.parquet','${DATA_DIR}/mmlu_processed/validation.parquet','${DATA_DIR}/triviaqa_new/test_1000.parquet','${DATA_DIR}/social_iqa/test.parquet']"
    export EPOCHS=1
else
    echo "Usage: $0 [gsm8k|multi_weighted]"; exit 1
fi
export EXPERIMENT_NAME="${MODEL_NAME}_grpo_${DATASET}"
echo "dataset=$DATASET model=$MODEL_PATH experiment=$EXPERIMENT_NAME seed=$SEED"

    python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${TEST_FILE}" \
    data.train_batch_size=512 \
    data.max_prompt_length=1024 \
    data.max_response_length=1024 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    ++data.seed=${SEED} \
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
    trainer.log_val_generations=5000
