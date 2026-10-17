#!/bin/bash
#SBATCH --job-name=prepare_data
#SBATCH --output=logs/prepare_data_%j.out
#SBATCH --nodes=1                # node count
#SBATCH --ntasks=1               # total number of tasks across all nodes
#SBATCH --cpus-per-task=50       # cpu-cores per task (>1 if multi-threaded tasks)
#SBATCH --mem-per-cpu=8G         # memory per cpu-core
#SBATCH --time=04:00:00          # total run time limit (HH:MM:SS)

# Usage: sbatch prepare_data.sh <input_directory>
# Example: sbatch prepare_data.sh infini-gram-outputs/low_accuracy_after_rl_olmo1b_20/v4_olmo-mix-1124_llama

set -e

INPUT_DIR="${1:?Error: Please provide an input directory as the first argument}"

# Remove trailing slash if present
INPUT_DIR="${INPUT_DIR%/}"

# Extract the base name for output directory naming
# e.g., "low_accuracy_after_rl_olmo1b_20/v4_olmo-mix-1124_llama" -> "low_accuracy_after_rl_olmo1b_20_v4_olmo-mix-1124_llama"
BASE_NAME=$(echo "$INPUT_DIR" | sed 's|infini-gram-outputs/||' | tr '/' '_')
OUTPUT_BASE="data/infini-gram/${BASE_NAME}"

echo "Input directory: $INPUT_DIR"
echo "Output base: $OUTPUT_BASE"
echo "----------------------------------------"

# Run from a shell with the Python environment of README.md ("Environment") activated; sbatch passes it to the job.

# Create output directory if it doesn't exist
mkdir -p "$OUTPUT_BASE"

# Find all *_dedup_*.json.gz files recursively and process each
find "$INPUT_DIR" -name "*_dedup_*.json.gz" -type f | while read -r json_file; do
    # Get the subdirectory name and filename
    subdir=$(dirname "$json_file")
    subdir_name=$(basename "$subdir")
    filename=$(basename "$json_file" .json.gz)
    
    # Create output path
    output_path="${OUTPUT_BASE}/${subdir_name}"
    
    echo "Processing: $json_file"
    echo "Output: $output_path"
    
    # Create output subdirectory
    mkdir -p "$(dirname "$output_path")"
    
    # Skip if output already exists
    if [ -f "${output_path}.npy" ]; then
        echo "Skipping (already exists): $output_path"
        echo "----------------------------------------"
        continue
    fi
    
    python prepare_memmap_dataset.py \
        "$json_file" \
        --tokenizer allenai/dolma2-tokenizer \
        --dtype uint32 \
        --ack-deprecated \
        -o "$output_path"
    
    echo "Done: $output_path"
    echo "----------------------------------------"
done

echo "All files processed!"
