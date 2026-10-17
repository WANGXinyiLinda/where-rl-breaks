#!/bin/bash
# Replay-mix sweep on the multi-task mixture (2026-09-20): Olmo2-1B released base, fixed 1B-token CPT budget with
# 0% / 3.5% / 50% (/ 100%, exists: OLMo-2-0425-1B-Base_pretrain_1BT_0701) targeted multi-task n=4 tokens, replay =
# uniformly sampled Olmo-mix documents, then the identical multi_weighted GRPO recipe (1 seed, ~16 h on 4 GPUs).
# The 0% model (random 1B CPT) already exists from the GSM8K sweep and only needs RL.
set -euo pipefail
cd "${VERL_DIR:?source scripts/env.sh first}"
PLAN=logs; JOBS=$PLAN/jobs_replay_20260918_0245.txt
echo "# replay-mix sweep on the multi-task mixture, $(date +%F)" >> $JOBS
sub() { local name=$1 deps=$2; shift 2; local flags=(--parsable --job-name="$name" --output="logs/$name.log")
  [ "$deps" != "-" ] && flags+=(--dependency="afterok:$deps"); while [ "$1" != "--" ]; do flags+=("$1"); shift; done; shift
  local id; id=$(sbatch "${flags[@]}" "$@"); echo "$id  $name  deps=$deps" | tee -a "$JOBS" >&2; echo "$id"; }
E() { local s="ALL"; for kv in "$@"; do s="$s,$kv"; done; echo "--export=$s"; }
RAND=tokenized/random_olmomix_1B_olmo2/merged_indexes_balanced/1000000000
TGT=tokenized/multi_weighted_zero_accuracy_after_grpo_olmo2_1b_base_n4/merged_indexes_balanced
VALBASE=infini-gram-outputs/multi_weighted_zero_accuracy_after_grpo_olmo2_1b_base_n4
RL_TIME=24:00:00

# 0% targeted: random 1B CPT model from the GSM8K sweep, RL on the mixture
sub grpo_multi_OLMo-2-0425-1B-Base_pretrain_random_1B-rlseed1 - --time=$RL_TIME \
    $(E MODEL_GLOB="checkpoints/random_olmomix_1B_olmo2/OLMo-2-0425-1B-Base_pretrain_random_1B/global_step_*/huggingface" MODEL_NAME=OLMo-2-0425-1B-Base_pretrain_random_1B-rlseed1 SEED=1) \
    -- scripts/train_rl/grpo_olmo2_1b_seed.sh multi_weighted >/dev/null

# 3.5% and 50% targeted: mix -> 1B-token CPT (4 GPUs, ~2.3 h) -> RL on the mixture
for spec in "35M_random965M:35000000:" "500M_random500M:1000000000:122070"; do
  tag=${spec%%:*}; rest=${spec#*:}; budget=${rest%%:*}; seqs=${rest#*:}
  proj=mix_multi_n4_${tag}_olmo2; MIX=tokenized/$proj/merged_indexes_balanced/1000000000
  m=$(sub $proj - $(E TARGETED=$TGT/$budget REPLAY=$RAND OUT=$MIX ${seqs:+TARGETED_SEQS=$seqs}) -- scripts/cpt/mix_tokenized.sh)
  p=$(sub pretrain_${proj}_OLMo2-1B "$m" --gpus=4 --time=8:00:00 \
      $(E TOKENIZED_DIR=$MIX MODEL_NAME=OLMo-2-0425-1B-Base EXPERIMENT_NAME=OLMo-2-0425-1B-Base_pretrain_mix${tag} INFINI_GRAM_BASE=$VALBASE) \
      -- scripts/cpt/pretrain_1B.sh $proj)
  sub grpo_multi_OLMo-2-0425-1B-Base_pretrain_mix${tag}-rlseed1 "$p" --time=$RL_TIME \
      $(E MODEL_GLOB="checkpoints/$proj/OLMo-2-0425-1B-Base_pretrain_mix${tag}/global_step_*/huggingface" MODEL_NAME=OLMo-2-0425-1B-Base_pretrain_mix${tag}-rlseed1 SEED=1) \
      -- scripts/train_rl/grpo_olmo2_1b_seed.sh multi_weighted >/dev/null
done
