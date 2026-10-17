#!/bin/bash
# Qwen3-1.7B-Base, General Reasoner corpora, BEFORE RL (2026-09-22): rule-graded eight-benchmark suite for the base, the six existing CPT
# models (transfer = Qwen3-4B-mined n3 at 35M/100M/1B; self-mined n3 at 35M/100M/1B) and four new 1B-token replay mixes built from the
# Qwen3-4B-mined n3 corpus (random only, 35M+965M, 100M+900M, 500M+500M random Olmo-mix) -> the Qwen3-1.7B analogue of tab:gr_prerl.
set -euo pipefail
cd "${VERL_DIR:?source scripts/env.sh first}"
PLAN=logs; JOBS=$PLAN/jobs_replay_20260918_0245.txt
echo "# Qwen3-1.7B pre-RL suite: base, existing CPT models, and 1B replay mixes (CPT + eval), $(date +%F)" >> $JOBS
sub() { local name=$1 deps=$2; shift 2; local flags=(--parsable --job-name="$name" --output="logs/$name.log")
  [ "$deps" != "-" ] && flags+=(--dependency="afterok:$deps"); while [ "$1" != "--" ]; do flags+=("$1"); shift; done; shift
  local id; id=$(sbatch "${flags[@]}" "$@"); echo "$id  $name  deps=$deps" | tee -a "$JOBS" >&2; echo "$id"; }
E() { local s="ALL"; for kv in "$@"; do s="$s,$kv"; done; echo "--export=$s"; }
VALBASE=infini-gram-outputs/general_reasoner_zero_accuracy_after_grpo_qwen3_4b_base_n3
# existing models: base + six CPT checkpoints
sub simple_eval_preRL_Qwen3-1.7B-Base_none - $(E MODEL_PATH=${MODEL_DIR}/Qwen3-1.7B-Base) -- scripts/eval/simple_eval_param.sh >/dev/null
for c in "general_reasoner_zero_accuracy_after_grpo_qwen3_4b_base_n3:transfer" "general_reasoner_zero_accuracy_after_grpo_qwen3_1.7b_base_n3:self"; do proj=${c%%:*}; tag=${c##*:}
  for b in 35000000:35M 100000000:100M 1000000000:1B; do
    sub simple_eval_preRL_Qwen3-1.7B-Base_${tag}_${b##*:} - $(E MODEL_GLOB="checkpoints/$proj/Qwen3-1.7B-Base_pretrain_${b%%:*}/global_step_*/huggingface") -- scripts/eval/simple_eval_param.sh >/dev/null
  done; done
# new 1B-token replay mixes: CPT (4 GPUs) -> eval
for spec in "random_olmomix_1B:random_1B:tokenized/random_olmomix_1B/merged_indexes_balanced/1000000000" \
            "mix_gr_n3_35M_random965M_qwen:mix35M_random965M:tokenized/mix_gr_n3_35M_random965M_qwen/merged_indexes_balanced/1000000000" \
            "mix_gr_n3_100M_random900M_qwen:mix100M_random900M:tokenized/mix_gr_n3_100M_random900M_qwen/merged_indexes_balanced/1000000000" \
            "mix_gr_n3_500M_random500M_qwen:mix500M_random500M:tokenized/mix_gr_n3_500M_random500M_qwen/merged_indexes_balanced/1000000000"; do
  proj=${spec%%:*}; rest=${spec#*:}; tag=${rest%%:*}; TD=${rest#*:}
  p=$(sub pretrain_${proj}_Qwen3-1.7B "-" --gpus=4 --time=8:00:00 \
      $(E TOKENIZED_DIR=$TD MODEL_NAME=Qwen3-1.7B-Base EXPERIMENT_NAME=Qwen3-1.7B-Base_pretrain_${tag} INFINI_GRAM_BASE=$VALBASE) \
      -- scripts/cpt/pretrain_4B.sh $proj)
  sub simple_eval_preRL_Qwen3-1.7B-Base_${tag} "$p" $(E MODEL_GLOB="checkpoints/$proj/Qwen3-1.7B-Base_pretrain_${tag}/global_step_*/huggingface") -- scripts/eval/simple_eval_param.sh >/dev/null
done
