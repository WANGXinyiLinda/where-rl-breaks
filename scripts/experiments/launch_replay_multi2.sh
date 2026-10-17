#!/bin/bash
# Multi-task mixture sweep, part 2 (2026-09-21): three more targeted fractions at the fixed 1B budget (100M, 200M, 700M targeted + random
# Olmo-mix) with two RL seeds each, and a second RL seed for the existing points (random only, 35M+random, 500M+random, 1B targeted alone).
# 100M uses the balanced 100M retrieval; 200M and 700M are seeded random subsets of the balanced 1B retrieval (as 500M was).
set -euo pipefail
cd "${VERL_DIR:?source scripts/env.sh first}"
PLAN=logs; JOBS=$PLAN/jobs_replay_20260918_0245.txt
echo "# multi-task mixture sweep part 2 (100M/200M/700M + random, 2 seeds; second seeds for the existing points), $(date +%F)" >> $JOBS
sub() { local name=$1 deps=$2; shift 2; local flags=(--parsable --job-name="$name" --output="logs/$name.log")
  [ "$deps" != "-" ] && flags+=(--dependency="afterok:$deps"); while [ "$1" != "--" ]; do flags+=("$1"); shift; done; shift
  local id; id=$(sbatch "${flags[@]}" "$@"); echo "$id  $name  deps=$deps" | tee -a "$JOBS" >&2; echo "$id"; }
E() { local s="ALL"; for kv in "$@"; do s="$s,$kv"; done; echo "--export=$s"; }
RAND=tokenized/random_olmomix_1B_olmo2/merged_indexes_balanced/1000000000
TGT=tokenized/multi_weighted_zero_accuracy_after_grpo_olmo2_1b_base_n4/merged_indexes_balanced
VALBASE=infini-gram-outputs/multi_weighted_zero_accuracy_after_grpo_olmo2_1b_base_n4
RL_TIME=24:00:00
rl() { local name=$1 deps=$2 glob=$3 seed=$4
  sub grpo_multi_${name}-rlseed$seed "$deps" --time=$RL_TIME $(E MODEL_GLOB="$glob" MODEL_NAME=${name}-rlseed$seed SEED=$seed) -- scripts/train_rl/grpo_olmo2_1b_seed.sh multi_weighted >/dev/null; }

# new fractions: mix -> CPT -> RL seeds 1 and 2
for spec in "100M_random900M:100000000:" "200M_random800M:1000000000:48828" "700M_random300M:1000000000:170898"; do
  tag=${spec%%:*}; rest=${spec#*:}; budget=${rest%%:*}; seqs=${rest#*:}
  proj=mix_multi_n4_${tag}_olmo2; MIX=tokenized/$proj/merged_indexes_balanced/1000000000
  m=$(sub $proj - $(E TARGETED=$TGT/$budget REPLAY=$RAND OUT=$MIX ${seqs:+TARGETED_SEQS=$seqs}) -- scripts/cpt/mix_tokenized.sh)
  p=$(sub pretrain_${proj}_OLMo2-1B "$m" --gpus=4 --time=8:00:00 \
      $(E TOKENIZED_DIR=$MIX MODEL_NAME=OLMo-2-0425-1B-Base EXPERIMENT_NAME=OLMo-2-0425-1B-Base_pretrain_mix${tag} INFINI_GRAM_BASE=$VALBASE) \
      -- scripts/cpt/pretrain_1B.sh $proj)
  for seed in 1 2; do rl OLMo-2-0425-1B-Base_pretrain_mix${tag} "$p" "checkpoints/$proj/OLMo-2-0425-1B-Base_pretrain_mix${tag}/global_step_*/huggingface" $seed; done
done
# second seeds for the existing sweep points (CPT models exist)
rl OLMo-2-0425-1B-Base_pretrain_random_1B - "checkpoints/random_olmomix_1B_olmo2/OLMo-2-0425-1B-Base_pretrain_random_1B/global_step_*/huggingface" 2
rl OLMo-2-0425-1B-Base_pretrain_mix35M_random965M - "checkpoints/mix_multi_n4_35M_random965M_olmo2/OLMo-2-0425-1B-Base_pretrain_mix35M_random965M/global_step_*/huggingface" 2
rl OLMo-2-0425-1B-Base_pretrain_mix500M_random500M - "checkpoints/mix_multi_n4_500M_random500M_olmo2/OLMo-2-0425-1B-Base_pretrain_mix500M_random500M/global_step_*/huggingface" 2
rl OLMo-2-0425-1B-Base_pretrain_1BT - "checkpoints/multi_weighted_zero_accuracy_after_grpo_olmo2_1b_base_n4/OLMo-2-0425-1B-Base_pretrain_1000000000/global_step_*/huggingface" 2
