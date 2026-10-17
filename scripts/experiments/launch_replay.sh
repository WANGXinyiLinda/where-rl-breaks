#!/bin/bash
# Replay-mix experiments (2026-09-18): does mixing uniformly sampled Olmo-mix documents into a 1B-token
# CPT budget keep the 35M targeted gain and avoid the 1B-token damage?  All nice=0, chained by dependency.
set -euo pipefail
cd "${VERL_DIR:?source scripts/env.sh first}"
PLAN=logs; JOBS=$PLAN/jobs_replay_$(date +%Y%m%d_%H%M).txt
sub() { local name=$1 deps=$2; shift 2; local flags=(--parsable --job-name="$name" --output="logs/$name.log")
  [ "$deps" != "-" ] && flags+=(--dependency="afterok:$deps"); while [ "$1" != "--" ]; do flags+=("$1"); shift; done; shift
  local id; id=$(sbatch "${flags[@]}" "$@"); echo "$id  $name  deps=$deps" | tee -a "$JOBS" >&2; echo "$id"; }
E() { local s="ALL"; for kv in "$@"; do s="$s,$kv"; done; echo "--export=$s"; }
RAND_OLMO=tokenized/random_olmomix_1B_olmo2/merged_indexes_balanced/1000000000
RAND_QWEN=tokenized/random_olmomix_1B/merged_indexes_balanced/1000000000
TGT_OLMO=tokenized/gsm8k_zero_accuracy_after_grpo_olmo2_1b_base_n5/merged_indexes_balanced/35000000
TGT_QWEN=tokenized/general_reasoner_zero_accuracy_after_grpo_qwen3_4b_base_n3/merged_indexes_balanced/35000000
MIX_OLMO=tokenized/mix_gsm8k_n5_35M_random965M_olmo2/merged_indexes_balanced/1000000000
MIX_QWEN=tokenized/mix_gr_n3_35M_random965M_qwen/merged_indexes_balanced/1000000000
VALBASE=infini-gram-outputs/gsm8k_zero_accuracy_after_grpo_olmo2_1b_base_n5

# ---- Olmo2-1B released base, GSM8K: random 1B alone, and 35M targeted + 965M random (2 RL seeds each)
t=$(sub tokenize_random_olmomix_1B_olmo2 - --time=4:00:00 $(E TOKEN_BUDGET=1000000000 MODEL_NAME=OLMo-2-0425-1B-Base TOKENIZED_DIR=$RAND_OLMO) -- scripts/cpt/tokenize.sh random_olmomix_1B)
m=$(sub mix_gsm8k_n5_35M_random965M_olmo2 "$t" $(E TARGETED=$TGT_OLMO REPLAY=$RAND_OLMO OUT=$MIX_OLMO) -- scripts/cpt/mix_tokenized.sh)
pr=$(sub pretrain_random_olmomix_1B_OLMo2-1B "$t" --gpus=4 --time=8:00:00 \
     $(E TOKENIZED_DIR=$RAND_OLMO MODEL_NAME=OLMo-2-0425-1B-Base EXPERIMENT_NAME=OLMo-2-0425-1B-Base_pretrain_random_1B INFINI_GRAM_BASE=$VALBASE) \
     -- scripts/cpt/pretrain_1B.sh random_olmomix_1B_olmo2)
pm=$(sub pretrain_mix_gsm8k_n5_35M_random965M_OLMo2-1B "$m" --gpus=4 --time=8:00:00 \
     $(E TOKENIZED_DIR=$MIX_OLMO MODEL_NAME=OLMo-2-0425-1B-Base EXPERIMENT_NAME=OLMo-2-0425-1B-Base_pretrain_mix35M_random965M INFINI_GRAM_BASE=$VALBASE) \
     -- scripts/cpt/pretrain_1B.sh mix_gsm8k_n5_35M_random965M_olmo2)
for seed in 1 2; do
  sub grpo_gsm8k_OLMo-2-0425-1B-Base_pretrain_random_1B-rlseed$seed "$pr" \
      $(E MODEL_GLOB="checkpoints/random_olmomix_1B_olmo2/OLMo-2-0425-1B-Base_pretrain_random_1B/global_step_*/huggingface" MODEL_NAME=OLMo-2-0425-1B-Base_pretrain_random_1B-rlseed$seed SEED=$seed) \
      -- scripts/train_rl/grpo_olmo2_1b_seed.sh gsm8k >/dev/null
  sub grpo_gsm8k_OLMo-2-0425-1B-Base_pretrain_mix35M_random965M-rlseed$seed "$pm" \
      $(E MODEL_GLOB="checkpoints/mix_gsm8k_n5_35M_random965M_olmo2/OLMo-2-0425-1B-Base_pretrain_mix35M_random965M/global_step_*/huggingface" MODEL_NAME=OLMo-2-0425-1B-Base_pretrain_mix35M_random965M-rlseed$seed SEED=$seed) \
      -- scripts/train_rl/grpo_olmo2_1b_seed.sh gsm8k >/dev/null
done

# ---- Qwen3-4B released base (General Reasoner corpus): 35M self-mined n3 + 965M random, pre-RL suite only
mq=$(sub mix_gr_n3_35M_random965M_qwen - $(E TARGETED=$TGT_QWEN REPLAY=$RAND_QWEN OUT=$MIX_QWEN) -- scripts/cpt/mix_tokenized.sh)
pq=$(sub pretrain_mix_gr_n3_35M_random965M_Qwen3-4B "$mq" --gpus=4 --time=12:00:00 \
     $(E TOKENIZED_DIR=$MIX_QWEN MODEL_NAME=Qwen3-4B-Base EXPERIMENT_NAME=Qwen3-4B-Base_pretrain_mix35M_random965M) \
     -- scripts/cpt/pretrain_4B.sh mix_gr_n3_35M_random965M_qwen)
sub simple_eval_preRL_Qwen3-4B-Base_mix35M_random965M "$pq" \
    $(E MODEL_GLOB="checkpoints/mix_gr_n3_35M_random965M_qwen/Qwen3-4B-Base_pretrain_mix35M_random965M/global_step_*/huggingface") -- scripts/eval/simple_eval_param.sh >/dev/null
# pre-RL suite for the n3 CPT models that the RL'd budget rows use (35M/100M/1B), rule-graded
for b in 35000000/global_step_16:n3_35M 100000000/global_step_47:n3_100M 1000000000/global_step_476:n3_1B; do
  sub simple_eval_preRL_Qwen3-4B-Base_${b#*:} - \
      $(E MODEL_PATH=checkpoints/general_reasoner_zero_accuracy_after_grpo_qwen3_4b_base_n3/Qwen3-4B-Base_pretrain_${b%%:*}/huggingface) -- scripts/eval/simple_eval_param.sh >/dev/null
done
echo "job list: $JOBS" >&2
