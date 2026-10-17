#!/bin/bash
#SBATCH --job-name=olmo_convert
#SBATCH --output=logs/%x.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
# Convert <run dir>/latest-unsharded to HF: sbatch convert_param.sh checkpoints/OLMo-1B/<run>
set -e
# Run from a shell with the Python environment of README.md ("Environment") activated; sbatch passes it to the job.
cd "${OLMO_DIR:?source scripts/env.sh first}"
python scripts/convert_olmo2_to_hf.py --input_dir "$1/latest-unsharded" --output_dir "$1/latest-unsharded-hf" --tokenizer_json_path ${TOKENIZER_JSON:-olmo_data/tokenizers/allenai_dolma2.json}
ls "$1/latest-unsharded-hf" | head
