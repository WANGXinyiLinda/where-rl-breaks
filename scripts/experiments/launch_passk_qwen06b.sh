#!/bin/bash
# pass@k on the GSM8K test set for the Qwen3-0.6B released-base trio of Table 2 (none / neutral-query control / ours, RL step 210)
# plus the untouched base model (sampled + greedy), same protocol as the Olmo2-1B and Qwen3-4B panels of fig:passk:
# 1319 questions, 32 samples at T=0.7, verl's GSM8K prompt and strict '#### N' reward. Queued 2026-09-23.
# NOTE: the control and ours step-210 exports held only the tokenizer; they were merged first (merge_hf.sh, ACTOR_DIR=.../global_step_210/actor)
# and their pass@k jobs resubmitted with --dependency=afterok:<merge job>; merges run with --mem=24G --cpus-per-task=4 --time=00:30:00
# so they backfill quickly (see jobs_passk_qwen06b_20260923.txt).
cd "${VERL_DIR:?source scripts/env.sh first}"
PLAN=logs; G=checkpoints/gsm8k; JOBS=$PLAN/jobs_passk_qwen06b_20260923.txt
COMMON="DATASET=openai/gsm8k,SPLIT=test,MAX_SAMPLES=1319,PROMPT_STYLE=verl_gsm8k,SCORER=verl_gsm8k"
sub() { local name=$1; shift; local id; id=$(sbatch --parsable --job-name="$name" --output="logs/$name.log" --time=03:00:00 "$@" scripts/analysis/generate_passk.sh); echo "$id  $name" | tee -a $JOBS; }
sub passk_gsm8ktest_Qwen3-0.6B_none    --export=ALL,MODEL_PATH=$G/Qwen3-0.6B-Base_grpo_gsm8k/global_step_210/actor/huggingface,$COMMON
sub passk_gsm8ktest_Qwen3-0.6B_control --export=ALL,MODEL_PATH=$G/Qwen3-0.6B-Base_pretrain_35MT_ablation_grpo_gsm8k/global_step_210/actor/huggingface,$COMMON
sub passk_gsm8ktest_Qwen3-0.6B_ours    --export=ALL,MODEL_PATH=$G/Qwen3-0.6B-Base_pretrain_35MT_grpo_gsm8k/global_step_210/actor/huggingface,$COMMON
BASE=${MODEL_DIR}/Qwen3-0.6B-Base
sub passk_gsm8ktest_Qwen3-0.6B_base        --export=ALL,MODEL_PATH=$BASE,OUT_DIR=$G/Qwen3-0.6B-Base,$COMMON
sub passk_gsm8ktest_greedy_Qwen3-0.6B_base --export=ALL,MODEL_PATH=$BASE,OUT_DIR=$G/Qwen3-0.6B-Base,$COMMON,K=1,TEMPERATURE=0,TAG=greedy
