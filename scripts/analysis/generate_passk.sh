#!/bin/bash
#SBATCH --job-name=generate_passk
#SBATCH --output=logs/%x.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --gpus=1
#SBATCH --time=16:00:00
#
# k rollouts per question with vLLM, verified, for pass@k curves (mining/generate_rollouts.py).
# Env: MODEL_PATH (HF dir), DATASET (openai/gsm8k | rasbt/math_full_minus_math500 | HuggingFaceH4/math-500 | cais/mmlu | a verl .parquet, scored with verl's reward), K (32),
#      MAX_SAMPLES (10000), SPLIT (train), PROMPT_STYLE, SCORER, TEMPERATURE (0.7), TAG (suffix for the output name), OUT_DIR (defaults to MODEL_PATH; use it when MODEL_PATH is a read-only hub snapshot),
#      MAX_TOKENS (generator default 4096; use 8192 for General Reasoner models, whose long outputs simple-evals allows 8192 tokens).
set -e
export PYTHONUNBUFFERED=1
# Run from a shell with the Python environment of README.md ("Environment") activated; sbatch passes it to the job.
export VLLM_USE_FLASHINFER_SAMPLER=0
cd "${VERL_DIR:?source scripts/env.sh first}"
K=${K:-32}; MAX_SAMPLES=${MAX_SAMPLES:-10000}; DATASET=${DATASET:-openai/gsm8k}
if [ -z "${MODEL_PATH:-}" ]; then echo "ERROR: MODEL_PATH unset"; exit 1; fi
short=$(basename "$DATASET" | sed 's/math_full_minus_math500/math/')
[ -n "${SHORT:-}" ] && short=$SHORT   # e.g. a verl parquet path -> short task name
# results go next to a local model; for a Hugging Face id they go to checkpoints/eval/<id>
[ -d "$MODEL_PATH" ] && _default_out=$MODEL_PATH || _default_out="checkpoints/eval/$(echo "$MODEL_PATH" | tr / _)"
OUT_DIR=${OUT_DIR:-$_default_out}; mkdir -p "$OUT_DIR"
OUT="${OUT_DIR}/rollouts_${short}${SPLIT:+_$SPLIT}_${MAX_SAMPLES}${PROMPT_STYLE:+_$PROMPT_STYLE}${TAG:+_$TAG}.jsonl"
if [ -s "$OUT" ]; then echo "exists: $OUT"; exit 0; fi
python mining/generate_rollouts.py \
  --model_path "$MODEL_PATH" --dataset "$DATASET" --split "${SPLIT:-train}" --k "$K" \
  --output "$OUT" --max_samples "$MAX_SAMPLES" --local_files_only ${PROMPT_STYLE:+--prompt_style $PROMPT_STYLE} ${SCORER:+--scorer $SCORER} ${TEMPERATURE:+--temperature $TEMPERATURE} ${MAX_TOKENS:+--max_tokens $MAX_TOKENS}
