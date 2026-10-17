#!/bin/bash
#SBATCH --job-name=simple_eval
#SBATCH --output=logs/%x.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --gpus=1
#SBATCH --time=06:00:00
#
# Greedy simple-evals suite (GSM8K, MATH-500, Minerva, OlympiadBench, AMC, AIME24/25, GPQA) for one HF model,
# fully offline: cached HF datasets and the model itself as the equality checker (no OpenAI calls).
# Env: MODEL_PATH (HF dir, or …/global_step_N/actor whose huggingface/ export exists). Results go to MODEL_PATH.
set -e
export PYTHONUNBUFFERED=1
[ -n "${HF_HOME:-}" ] && export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
# Run from a shell with the Python environment of README.md ("Environment") activated; sbatch passes it to the job.
export VLLM_USE_FLASHINFER_SAMPLER=0
export SIMPLE_EVAL_NUM_THREADS="${SIMPLE_EVAL_NUM_THREADS:-50}"
cd "${VERL_DIR:?source scripts/env.sh first}"
if [ -n "${MODEL_GLOB:-}" ]; then MODEL_PATH=$(ls -d ${MODEL_GLOB} 2>/dev/null | sort -V | tail -1); fi
if [ -z "${MODEL_PATH:-}" ]; then echo "ERROR: MODEL_PATH unset (MODEL_GLOB=${MODEL_GLOB:-})"; exit 1; fi
[ -d "$MODEL_PATH/huggingface" ] && MODEL_PATH="$MODEL_PATH/huggingface"
if [ -d "$MODEL_PATH" ]; then
  if ! ls "$MODEL_PATH"/*.safetensors >/dev/null 2>&1; then echo "ERROR: no safetensors in $MODEL_PATH (export the actor first: scripts/eval/merge_hf.sh)"; exit 1; fi
  OUT_DIR=${OUT_DIR:-$MODEL_PATH}
else
  OUT_DIR=${OUT_DIR:-"checkpoints/eval/$(echo "$MODEL_PATH" | tr / _)"}   # a Hugging Face model id
fi
mkdir -p "$OUT_DIR"
VLLM_PORT=$(get_free_port)
VLLM_LOG="logs/vllm_serve_${SLURM_JOB_ID:-$$}.log"
python -m evaluation.run_vllm_serve "$MODEL_PATH" --tensor-parallel-size 1 --port "$VLLM_PORT" > "$VLLM_LOG" 2>&1 &
VLLM_PID=$!
cleanup() { kill $VLLM_PID 2>/dev/null || true; }
trap cleanup EXIT
echo "Waiting for vLLM server on port $VLLM_PORT..."
for i in $(seq 1 180); do
  if curl -s -o /dev/null -w "%{http_code}" "http://localhost:${VLLM_PORT}/v1/models" 2>/dev/null | grep -q 200; then echo "vLLM ready"; break; fi
  if ! kill -0 $VLLM_PID 2>/dev/null; then echo "vLLM exited:"; tail -50 "$VLLM_LOG"; exit 1; fi
  sleep 5
done
python -m evaluation.simple-evals.run_simple_evals_qwen \
  --model "$MODEL_PATH" --output_dir "$OUT_DIR" --temperature 0 --n-repeats 1 --pass-k 1 \
  --port "$VLLM_PORT" --checker local
ls "$OUT_DIR"/*.json | head -20
