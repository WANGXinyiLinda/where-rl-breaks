#!/bin/bash
#SBATCH --job-name=Qwen3-1.7B_pretrain_random_olmo-mix     # create a short name for your job
#SBATCH --output=logs/Qwen3-1.7B_pretrain_random_olmo-mix.log
#SBATCH --nodes=1                # node count
#SBATCH --ntasks=1               # total number of tasks across all nodes
#SBATCH --cpus-per-task=16        # cpu-cores per task (>1 if multi-threaded tasks)
#SBATCH --mem-per-cpu=8G         # memory per cpu-core (4G is default)
#SBATCH --gpus=1                 # number of gpus per node
#SBATCH --time=02:00:00          # total run time limit (HH:MM:SS)

# Parse command line arguments
# DATASET=${1:-"random_olmo-mix"}
DATASET=${1:-"random_olmo-mix"}
# DATASET=${1:-"megamath-web-pro"}

# Add debugging environment variables
export HYDRA_FULL_ERROR=1
export VERL_LOGGING_LEVEL=DEBUG
export MODEL_DIR=${MODEL_DIR:?source scripts/env.sh first}
export MODEL_NAME=${MODEL_NAME:-"Qwen3-1.7B"}
export EPOCHS=1
export GPUS=1

if [ "$DATASET" = "megamath-web-pro" ]; then
    export TRAIN_FILE=${DATA_DIR}/MegaMath/megamath-web-pro/000_00000.parquet
else
    export TRAIN_FILE=infini-gram-outputs/old/${DATASET}.parquet
fi
export EXPERIMENT_NAME="${MODEL_NAME}_pretrain_${DATASET}_${EPOCHS}epochs"

echo "Using dataset: $DATASET"
echo "Train files: $TRAIN_FILE"

    torchrun --standalone --nnodes=1 --nproc_per_node=${GPUS} \
    -m verl.trainer.fsdp_sft_trainer \
    data.train_files="[${TRAIN_FILE}]" \
    data.val_files="[${TRAIN_FILE}]" \
    data.custom_cls.name=PretrainDataset \
    data.text_key=text \
    data.max_length=4096 \
    data.train_batch_size=512 \
    data.micro_batch_size_per_gpu=1 \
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