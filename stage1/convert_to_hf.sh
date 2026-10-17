#!/bin/bash
#SBATCH --job-name=OLMo2-1B-stage2-continue-pretrain-35MT-seed42     # create a short name for your job
#SBATCH --output=logs/OLMo2-1B-stage2-continue-pretrain-35MT-seed42.log
#SBATCH --nodes=1                # node count
#SBATCH --ntasks=1               # total number of tasks across all nodes
#SBATCH --cpus-per-task=32       # cpu-cores per task (>1 if multi-threaded tasks)
#SBATCH --mem-per-cpu=8G         # memory per cpu-core (4G is default)
#SBATCH --gpus=1                  # number of gpus per node
#SBATCH --time=02:00:00          # total run time limit (HH:MM:SS)

# Run from a shell with the Python environment of README.md ("Environment") activated; sbatch passes it to the job.

python scripts/convert_olmo2_to_hf.py \
    --input_dir checkpoints/OLMo-1B-new/OLMo2-1B-stage1-continue-pretrain-35MT_low_acc_6gram-stage2-seed42/latest-unsharded \
    --output_dir checkpoints/OLMo-1B-new/OLMo2-1B-stage1-continue-pretrain-35MT_low_acc_6gram-stage2-seed42/latest-unsharded-hf