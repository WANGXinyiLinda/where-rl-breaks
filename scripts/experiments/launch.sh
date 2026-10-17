#!/bin/bash
# Submit the ICLR-2027 experiment plan (README.md section 5 of the paper repo) in priority order.
# Priority is expressed with --nice (lower = scheduled first) and stage order with --dependency.
# Usage: bash scripts/experiments/launch.sh [--dry-run] [phases]   e.g. "0 1 2 3 4 5" (default all)
set -euo pipefail
cd "${VERL_DIR:?source scripts/env.sh first}"
DRY=0; if [ "${1:-}" = "--dry-run" ]; then DRY=1; shift; fi
PHASES=${*:-"0 1 2 3 4 5"}
PLAN=logs
JOBS=$PLAN/jobs_$(date +%Y%m%d_%H%M).txt
OLMO=${OLMO_DIR}/checkpoints/OLMo-1B
MODELS=${MODEL_DIR}
has() { case " $PHASES " in *" $1 "*) return 0;; *) return 1;; esac; }

# sub <name> <nice> <deps-or-"-"> <extra sbatch flags...> -- <script> [args]
sub() {
  local name=$1 nice=$2 deps=$3; shift 3
  local flags=(--parsable --job-name="$name" --output="logs/$name.log" --nice="$nice")
  [ "$deps" != "-" ] && flags+=(--dependency="afterok:$deps")
  while [ "$1" != "--" ]; do flags+=("$1"); shift; done; shift
  if [ $DRY -eq 1 ]; then echo "[dry] sbatch ${flags[*]} $*" >&2; echo "DRY_$name"; return; fi
  local id; id=$(sbatch "${flags[@]}" "$@")
  echo "$id  $name  deps=$deps  nice=$nice" >> "$JOBS"; echo "$id  $name" >&2; echo "$id"
}
E() { local s="ALL"; for kv in "$@"; do s="$s,$kv"; done; echo "--export=$s"; }

# ---------------- Phase 0: analyses and the missing baseline evaluation (nice 0) ----------------
if has 0; then
  sub count_queries 0 - -- scripts/retrieval/count_queries.sh >/dev/null
  sub simple_eval_Qwen3-1.7B-Base_grpo_general_reasoner_step100 0 - \
      $(E MODEL_PATH=checkpoints/general_reasoner/Qwen3-1.7B-Base_grpo_general_reasoner/global_step_100/actor/huggingface) \
      -- scripts/eval/simple_eval_param.sh >/dev/null
  m=$(sub merge_Qwen3-1.7B-Base_pretrain_n3_self_35MT_0625_step100 0 - \
      $(E ACTOR_DIR=checkpoints/general_reasoner/Qwen3-1.7B-Base_pretrain_n3_self_35MT_0625_grpo_general_reasoner/global_step_100/actor) \
      -- scripts/eval/merge_hf.sh)
  sub simple_eval_Qwen3-1.7B-Base_pretrain_n3_self_35MT_0625_step100 0 "$m" \
      $(E MODEL_PATH=checkpoints/general_reasoner/Qwen3-1.7B-Base_pretrain_n3_self_35MT_0625_grpo_general_reasoner/global_step_100/actor/huggingface) \
      -- scripts/eval/simple_eval_param.sh >/dev/null
fi

# ---------------- Phase 1: seeds for the headline GSM8K results (nice 0, 4 GPUs, 6 h) ----------------
if has 1; then
  for seed in 2 3; do
    # pipeline A: stage-1 insertion, then shortened stage 2 (models from the OLMo trainer)
    for run in OLMo2-1B-stage1-full-stage2-seed42 OLMo2-1B-stage1-continue-pretrain-35MT-full-stage2-seed42 OLMo2-1B-stage1-continue-pretrain-35MT-ablation-full-stage2-seed42; do
      sub "grpo_gsm8k_${run}-rlseed${seed}" 0 - $(E MODEL_PATH=$OLMO/$run/latest-unsharded-hf MODEL_NAME=${run}-rlseed${seed} SEED=$seed) \
          -- scripts/train_rl/grpo_olmo2_1b_seed.sh gsm8k >/dev/null
    done
  done
  for seed in 2 3; do
    # pipeline C: released base, random-Olmo-mix control, self-mined 35M corpus
    sub "grpo_gsm8k_OLMo-2-0425-1B-Base-rlseed${seed}" 0 - $(E MODEL_PATH=$MODELS/OLMo-2-0425-1B-Base MODEL_NAME=OLMo-2-0425-1B-Base-rlseed${seed} SEED=$seed) \
        -- scripts/train_rl/grpo_olmo2_1b_seed.sh gsm8k >/dev/null
    sub "grpo_gsm8k_OLMo-2-0425-1B-Base_pretrain_random_olmo-mix-rlseed${seed}" 0 - \
        $(E MODEL_PATH=checkpoints/random_olmo-mix/OLMo-2-0425-1B-Base_pretrain_random_olmo-mix_1epochs/global_step_17/huggingface MODEL_NAME=OLMo-2-0425-1B-Base_pretrain_random_olmo-mix_1epochs-rlseed${seed} SEED=$seed) \
        -- scripts/train_rl/grpo_olmo2_1b_seed.sh gsm8k >/dev/null
    sub "grpo_gsm8k_OLMo-2-0425-1B-Base_pretrain_35MT_0703-rlseed${seed}" 0 - \
        $(E MODEL_PATH=checkpoints/gsm8k_zero_accuracy_after_grpo_olmo2_1b_base_n5/OLMo-2-0425-1B-Base_pretrain_35000000/global_step_16/huggingface MODEL_NAME=OLMo-2-0425-1B-Base_pretrain_35MT_0703-rlseed${seed} SEED=$seed) \
        -- scripts/train_rl/grpo_olmo2_1b_seed.sh gsm8k >/dev/null
  done
fi

# ---------------- Phase 2: matched control for the self-mined pipeline (nice 100) ----------------
if has 2; then
  DS=gsm8k_high_accuracy_after_grpo_olmo2_1b_base_n5
  s1=$(sub search_hiacc_gsm8k_dolmino 100 - --time=12:00:00 $(E QUERIES_FILE=data/queries/queries_gsm8k_high_acc.txt INDEX=dolmino-mix-1124 OUT=$DS) -- scripts/retrieval/search.sh)
  s2=$(sub search_hiacc_gsm8k_nodclm 100 - --time=16:00:00 $(E QUERIES_FILE=data/queries/queries_gsm8k_high_acc.txt INDEX=olmoe-mix-0924-nodclm OUT=$DS) -- scripts/retrieval/search.sh)
  s3=$(sub search_hiacc_gsm8k_dclm 100 - --time=40:00:00 $(E QUERIES_FILE=data/queries/queries_gsm8k_high_acc.txt INDEX=olmoe-mix-0924-dclm OUT=$DS) -- scripts/retrieval/search.sh)
  t=$(sub tokenize_${DS}_35MT 100 "$s1:$s2:$s3" --time=06:00:00 $(E TOKEN_BUDGET=35000000 MODEL_NAME=OLMo-2-0425-1B-Base) -- scripts/cpt/tokenize.sh $DS)
  p=$(sub pretrain_${DS}_35MT 100 "$t" --time=03:00:00 --gpus=1 $(E TOKEN_BUDGET=35000000 MODEL_NAME=OLMo-2-0425-1B-Base) -- scripts/cpt/pretrain_1B.sh $DS)
  for seed in 1 2 3; do
    sub "grpo_gsm8k_OLMo-2-0425-1B-Base_pretrain_highacc_35MT-rlseed${seed}" 100 "$p" \
        $(E MODEL_GLOB="checkpoints/$DS/OLMo-2-0425-1B-Base_pretrain_35000000/global_step_*/huggingface" MODEL_NAME=OLMo-2-0425-1B-Base_pretrain_highacc_35MT-rlseed${seed} SEED=$seed) \
        -- scripts/train_rl/grpo_olmo2_1b_seed.sh gsm8k >/dev/null
  done
fi

# ---------------- Phase 3: content ablation, trigger-only vs. trigger + traversal (nice 200) ----------------
if has 3; then
  SRC=gsm8k_zero_accuracy_after_grpo_olmo2_1b_base_n5
  for mode in triggeronly traversal; do
    DS=gsm8k_n5_${mode}
    f=$(sub filter_${DS} 200 - $(E SRC=$SRC DST=$DS MODE=$mode) -- scripts/retrieval/filter_windows.sh)
    t=$(sub tokenize_${DS}_35MT 200 "$f" --time=06:00:00 $(E TOKEN_BUDGET=35000000 MODEL_NAME=OLMo-2-0425-1B-Base) -- scripts/cpt/tokenize.sh $DS)
    p=$(sub pretrain_${DS}_35MT 200 "$t" --time=03:00:00 --gpus=1 $(E TOKEN_BUDGET=35000000 MODEL_NAME=OLMo-2-0425-1B-Base) -- scripts/cpt/pretrain_1B.sh $DS)
    for seed in 1 2; do
      sub "grpo_gsm8k_OLMo-2-0425-1B-Base_pretrain_${mode}_35MT-rlseed${seed}" 200 "$p" \
          $(E MODEL_GLOB="checkpoints/$DS/OLMo-2-0425-1B-Base_pretrain_35000000/global_step_*/huggingface" MODEL_NAME=OLMo-2-0425-1B-Base_pretrain_${mode}_35MT-rlseed${seed} SEED=$seed) \
          -- scripts/train_rl/grpo_olmo2_1b_seed.sh gsm8k >/dev/null
    done
  done
fi

# ---------------- Phase 4: pass@k for CPT+RL (nice 300, 1 GPU) ----------------
if has 4; then
  G=checkpoints/gsm8k
  sub passk_gsm8k_A-base 300 - --time=08:00:00 $(E MODEL_PATH=$G/OLMo2-1B-stage1-full-stage2-seed42_grpo_gsm8k/global_step_210/actor/huggingface DATASET=openai/gsm8k) -- scripts/analysis/generate_passk.sh >/dev/null
  for run in OLMo2-1B-stage1-continue-pretrain-35MT-full-stage2-seed42_grpo_gsm8k OLMo2-1B-stage1-continue-pretrain-35MT-ablation-full-stage2-seed42_grpo_gsm8k; do
    m=$(sub merge_${run}_step210 300 - $(E ACTOR_DIR=$G/$run/global_step_210/actor) -- scripts/eval/merge_hf.sh)
    sub passk_gsm8k_${run} 300 "$m" --time=08:00:00 $(E MODEL_PATH=$G/$run/global_step_210/actor/huggingface DATASET=openai/gsm8k) -- scripts/analysis/generate_passk.sh >/dev/null
  done
  for run in Qwen3-4B-Base_grpo_general_reasoner Qwen3-4B-Base_pretrain_35MT_grpo_general_reasoner; do
    for ds in openai/gsm8k rasbt/math_full_minus_math500 cais/mmlu; do
      sub "passk_$(basename $ds | cut -c1-12)_${run}_step35" 300 - --time=16:00:00 $(E MODEL_PATH=checkpoints/general_reasoner/$run/step_35_hf DATASET=$ds) -- scripts/analysis/generate_passk.sh >/dev/null
    done
  done
fi

# ---------------- Phase 5: General Reasoner to completion (nice 1000, 4 GPUs, 60 h), then evaluate ----------------
if has 5; then
  g1=$(sub grpo_gr_Qwen3-1.7B-Base_full 1000 - $(E MODEL_PATH=$MODELS/Qwen3-1.7B-Base MODEL_NAME=Qwen3-1.7B-Base_full) -- scripts/train_rl/grpo_qwen3_1.7b_general_reasoner.sh)
  g2=$(sub grpo_gr_Qwen3-1.7B-Base_pretrain_n3_self_35MT_0625_resume 1000 - \
       $(E MODEL_PATH=checkpoints/general_reasoner_zero_accuracy_after_grpo_qwen3_1.7b_base_n3/Qwen3-1.7B-Base_pretrain_35000000/global_step_16/huggingface MODEL_NAME=Qwen3-1.7B-Base_pretrain_n3_self_35MT_0625) \
       -- scripts/train_rl/grpo_qwen3_1.7b_general_reasoner.sh)
  for pair in "Qwen3-1.7B-Base_full_grpo_general_reasoner:$g1" "Qwen3-1.7B-Base_pretrain_n3_self_35MT_0625_grpo_general_reasoner:$g2"; do
    run=${pair%%:*}; dep=${pair##*:}
    m=$(sub merge_${run}_step226 1000 "$dep" $(E ACTOR_DIR=checkpoints/general_reasoner/$run/global_step_226/actor) -- scripts/eval/merge_hf.sh)
    sub simple_eval_${run}_step226 1000 "$m" $(E MODEL_PATH=checkpoints/general_reasoner/$run/global_step_226/actor/huggingface) -- scripts/eval/simple_eval_param.sh >/dev/null
  done
fi
[ $DRY -eq 0 ] && echo "job list written to $JOBS"
exit 0
