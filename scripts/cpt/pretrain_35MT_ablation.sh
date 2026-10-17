#!/bin/bash
#SBATCH --job-name=OLMo-2-1124-7B-Base_pretrain_35MT_ablation     # create a short name for your job
#SBATCH --output=logs/OLMo-2-1124-7B-Base_pretrain_35MT_ablation.log
#SBATCH --nodes=1                # node count
#SBATCH --ntasks=1               # total number of tasks across all nodes
#SBATCH --cpus-per-task=16        # cpu-cores per task (>1 if multi-threaded tasks)
#SBATCH --mem-per-cpu=8G         # memory per cpu-core (4G is default)
#SBATCH --gpus=4                 # number of gpus per node
#SBATCH --time=03:00:00          # total run time limit (HH:MM:SS)

# Parse command line arguments
DATASET=${1:-"35MT_ablation"}  # Default to "megamath-web-pro" if no argument provided

# Add debugging environment variables
export HYDRA_FULL_ERROR=1
export VERL_LOGGING_LEVEL=DEBUG
export DATA_DIR=${DATA_DIR:?source scripts/env.sh first}
export MODEL_DIR=${MODEL_DIR:?source scripts/env.sh first}
export MODEL_NAME=${MODEL_NAME:-"OLMo-2-1124-7B-Base"}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-"${MODEL_NAME}_pretrain_${DATASET}"}
export EPOCHS=1
export GPUS=1

# Set dataset files based on argument
export TRAIN_FILE="${OLMO_DIR}/infini-gram-outputs/old/1_v4_olmo-mix-1124_llama_dedup_0.parquet,\
${OLMO_DIR}/infini-gram-outputs/old/1_v4_olmo-mix-1124_llama_dedup_1.parquet, \
${OLMO_DIR}/infini-gram-outputs/old/1_v4_olmo-mix-1124_llama_dedup_2.parquet, \
${OLMO_DIR}/infini-gram-outputs/old/first_v4_olmo-mix-1124_llama_dedup_0.parquet, \
${OLMO_DIR}/infini-gram-outputs/old/first_v4_olmo-mix-1124_llama_dedup_1.parquet, \
${OLMO_DIR}/infini-gram-outputs/old/first_v4_olmo-mix-1124_llama_dedup_2.parquet, \
${OLMO_DIR}/infini-gram-outputs/old/first_v4_olmo-mix-1124_llama_dedup_3.parquet, \
${OLMO_DIR}/infini-gram-outputs/old/step1_v4_olmo-mix-1124_llama_dedup_0.parquet"
export TEST_FILE="${OLMO_DIR}/infini-gram-outputs/old/first_v4_olmo-mix-1124_llama_dedup_4.parquet"

echo "Using dataset: $DATASET"
echo "Train files: $TRAIN_FILE"

    torchrun --standalone --nnodes=1 --nproc_per_node=${GPUS} \
    -m verl.trainer.fsdp_sft_trainer \
    data.train_files="[${TRAIN_FILE}]" \
    data.val_files="[${TEST_FILE}]" \
    data.custom_cls.name=PretrainDataset \
    data.text_key=text \
    data.max_length=2048 \
    data.train_batch_size=512 \
    data.micro_batch_size_per_gpu=1 \
    data.max_num_train_data=9216 \
    data.max_num_val_data=1000 \
    data.shuffle=False \
    optim.lr=5e-5 \
    model.partial_pretrain=${MODEL_DIR}/${MODEL_NAME} \
    trainer.project_name=${DATASET} \
    trainer.experiment_name=${EXPERIMENT_NAME} \
    trainer.total_epochs=${EPOCHS} \
    trainer.logger='["console","wandb"]' \
    trainer.save_freq=10 \
    trainer.test_freq=10 \
    trainer.n_gpus_per_node=${GPUS} \
    trainer.nnodes=1 \