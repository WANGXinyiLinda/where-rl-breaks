#!/bin/bash
#SBATCH --job-name=Qwen3-4B-Base_pretrain_n5_n3_mixed_100MT_0618_grpo_general_reasoner    # create a short name for your job
#SBATCH --output=logs/Qwen3-4B-Base_pretrain_n5_n3_mixed_100MT_0618_grpo_general_reasoner.log
#SBATCH --nodes=1                # node count
#SBATCH --ntasks=1               # total number of tasks across all nodes
#SBATCH --cpus-per-task=32       # cpu-cores per task (>1 if multi-threaded tasks)
#SBATCH --mem-per-cpu=8G         # memory per cpu-core (4G is default)
#SBATCH --gpus=4                 # number of gpus per node
#SBATCH --time=24:00:00          # total run time limit (HH:MM:SS)

# Parse command line arguments
DATASET=${1:-"general_reasoner"}  # Default to "general_reasoner" if no argument provided

# Add debugging environment variables
export HYDRA_FULL_ERROR=1
export VERL_LOGGING_LEVEL=DEBUG
export DATA_DIR=${DATA_DIR:?source scripts/env.sh first}
export MODEL_PATH=${MODEL_PATH:-"checkpoints/general_reasoner_zero_accuracy_after_grpo_qwen3_4b_base_n5_n3_mixed/Qwen3-4B-Base_pretrain_100000000/global_step_47/huggingface"}
if [ -n "${MODEL_GLOB:-}" ]; then MODEL_PATH=$(ls -d ${MODEL_GLOB} 2>/dev/null | sort -V | tail -1); fi   # newest match of a glob
export MODEL_NAME=${MODEL_NAME:-"Qwen3-4B-Base_pretrain_n5_n3_mixed_100MT_0618"}

export TRAIN_FILE=${TRAIN_FILE:-"${DATA_DIR}/webinstruct-verified/train.parquet"}
export TEST_FILE=${TEST_FILE:-"${DATA_DIR}/webinstruct-verified/test.parquet"}
export EXPERIMENT_NAME="${MODEL_NAME}_grpo_general_reasoner"
export EPOCHS=1

echo "Using dataset: $DATASET"
echo "Train file: $TRAIN_FILE"
echo "Test file: $TEST_FILE"

    python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    reward_model.enable=True \
    reward_model.model.path="${DATA_DIR}/general-reasoner-verifier" \
    reward_model.strategy=verifier \
    reward_model.reward_manager=naive \
    reward_model.micro_batch_size=0 \
    data.train_files=${TRAIN_FILE} \
    data.val_files=${TEST_FILE} \
    data.train_batch_size=1024 \
    data.val_batch_size=500 \
    data.max_prompt_length=1024 \
    data.max_response_length=2048 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=${MODEL_PATH} \
    actor_rollout_ref.actor.optim.lr=5e-7 \
    actor_rollout_ref.actor.clip_ratio=0.3 \
    actor_rollout_ref.actor.clip_ratio_c=10 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=256 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.0001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0.001 \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.model.enable_gradient_checkpointing=False \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.35 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.strategy=fsdp2 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192 \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=8192 \
    algorithm.kl_ctrl.kl_coef=0.001 \
    trainer.project_name=${DATASET} \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.save_freq=5 \
    trainer.test_freq=10 \
    trainer.total_epochs=${EPOCHS} \
    trainer.resume_mode=auto \
    trainer.max_actor_ckpt_to_keep=1 \
    trainer.log_val_generations=1000 \