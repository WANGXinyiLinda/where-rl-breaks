#!/bin/bash
# pass@k on MATH-500 for the Qwen3-1.7B General Reasoner trio of tab:gr at RL step 226 (no CPT / Qwen3-4B-mined "transfer" 35M /
# self-mined 35M) plus the untouched Qwen3-1.7B base (sampled + greedy): 500 problems, 32 samples at T=0.7, chat prompt with boxed
# answers, 8192 new tokens (simple-evals' limit; the 4096 default truncated ~11% of the CPT+RL outputs in the June runs), then rule-graded
# with mining/rescore_rollouts.py (*.rescored.jsonl). Queued 2026-09-23.
cd "${VERL_DIR:?source scripts/env.sh first}"
PLAN=logs; G=checkpoints/general_reasoner; JOBS=$PLAN/jobs_passk_gr17b_20260923.txt
COMMON="DATASET=HuggingFaceH4/math-500,SPLIT=test,MAX_SAMPLES=500,MAX_TOKENS=8192,TAG=8k"
sub() { local name=$1; shift; local id; id=$(sbatch --parsable --job-name="$name" --output="logs/$name.log" --time=08:00:00 "$@" scripts/analysis/generate_passk.sh); echo "$id  $name" | tee -a $JOBS; echo $id; }
ids=""
ids="$ids:$(sub passk_math500_Qwen3-1.7B-GR_none     --export=ALL,MODEL_PATH=$G/Qwen3-1.7B-Base_full_grpo_general_reasoner/global_step_226/actor/huggingface,$COMMON | tail -1)"
ids="$ids:$(sub passk_math500_Qwen3-1.7B-GR_transfer --export=ALL,MODEL_PATH=$G/Qwen3-1.7B-Base_pretrain_n3_35MT_grpo_general_reasoner_0617_grpo_general_reasoner/global_step_226/actor/huggingface,$COMMON | tail -1)"
ids="$ids:$(sub passk_math500_Qwen3-1.7B-GR_self     --export=ALL,MODEL_PATH=$G/Qwen3-1.7B-Base_pretrain_n3_self_35MT_0625_grpo_general_reasoner/global_step_226/actor/huggingface,$COMMON | tail -1)"
BASE=${MODEL_DIR}/Qwen3-1.7B-Base
ids="$ids:$(sub passk_math500_Qwen3-1.7B_base        --export=ALL,MODEL_PATH=$BASE,OUT_DIR=$G/Qwen3-1.7B-Base,$COMMON | tail -1)"
ids="$ids:$(sub passk_math500_greedy_Qwen3-1.7B_base --export=ALL,MODEL_PATH=$BASE,OUT_DIR=$G/Qwen3-1.7B-Base,$COMMON,K=1,TEMPERATURE=0,TAG=8k_greedy | tail -1)"
F="$G/Qwen3-1.7B-Base_full_grpo_general_reasoner/global_step_226/actor/huggingface/rollouts_math-500_test_500_8k.jsonl
$G/Qwen3-1.7B-Base_pretrain_n3_35MT_grpo_general_reasoner_0617_grpo_general_reasoner/global_step_226/actor/huggingface/rollouts_math-500_test_500_8k.jsonl
$G/Qwen3-1.7B-Base_pretrain_n3_self_35MT_0625_grpo_general_reasoner/global_step_226/actor/huggingface/rollouts_math-500_test_500_8k.jsonl
$G/Qwen3-1.7B-Base/rollouts_math-500_test_500_8k.jsonl $G/Qwen3-1.7B-Base/rollouts_math-500_test_500_8k_greedy.jsonl"
r=$(sbatch --parsable --job-name=rescore_passk_gr17b --output=logs/rescore_passk_gr17b.log --dependency=afterok${ids} --export=ALL,FILES="$(echo $F)" scripts/analysis/rescore_files.sh)
echo "$r  rescore_passk_gr17b  deps=afterok${ids}" | tee -a $JOBS
