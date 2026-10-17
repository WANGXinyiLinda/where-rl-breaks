#!/bin/bash
# Single entry point for the paper's pipeline. Runs each step with sbatch when it exists (else bash), from the
# defaults in scripts/env.sh. Nothing has to be set by hand; see AGENTS.md for every knob.
usage() { cat <<'EOF'
usage: ./run.sh [--dry-run] <command> [args]
  data <gsm8k|mmlu|triviaqa|social_iqa|general_reasoner|all>     build the RL parquet files in $DATA_DIR
  rl <model-id-or-path> <dataset> [NAME=<experiment prefix>]     GRPO (dataset: gsm8k, multi, mmlu, social_iqa,
                                                                  triviaqa, general_reasoner)
  mine <run-dir> [step]                                          failure n-grams of a run -> <run-dir>/queries.txt
  retrieve <queries.txt> <out-name>                              infini-gram retrieval -> infini-gram-outputs/<out-name>
  cpt <out-name> <model-id-or-path> [token-budget=35000000]      tokenize + continued pretraining -> checkpoints/<out-name>/
  eval <hf-dir-or-actor-dir-or-model-id>                         greedy suite: GSM8K, MATH-500, Minerva, OlympiadBench, AMC, AIME 24/25, GPQA
  example                                                        the whole OLMo2-1B GSM8K chain (data, rl, mine, retrieve, cpt, rl)
Environment: RUN=bash|sbatch (default: sbatch if available), SBATCH_ARGS="--partition=..." (extra sbatch flags),
  MODEL=<model for `example`> (default allenai/OLMo-2-0425-1B), FAMILY=<olmo2_1b|olmo2_7b|qwen3_0.6b|qwen3_1.7b|qwen3_4b>
  when it cannot be inferred from the model name, plus everything in scripts/env.sh (DATA_DIR, MODEL_DIR, ...).
EOF
}
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
DRY=0; ARGS=()
for a in "$@"; do [ "$a" = "--dry-run" ] && DRY=1 || ARGS+=("$a"); done
set -- "${ARGS[@]+"${ARGS[@]}"}"
[ $# -ge 1 ] || { usage; exit 1; }
source scripts/env.sh
mkdir -p logs
RUN=${RUN:-$(command -v sbatch >/dev/null 2>&1 && echo sbatch || echo bash)}
SBATCH_ARGS=${SBATCH_ARGS:-}
INDEXES="dolmino-mix-1124 olmoe-mix-0924-nodclm olmoe-mix-0924-dclm"

die() { echo "run.sh: $*" >&2; exit 1; }
# submit <job-name> <afterok-deps or ""> "<VAR=val ...>" <script> [script args]  -> prints the job id (or "bash")
submit() {
  local name=$1 deps=$2 envs=$3 script=$4; shift 4
  local e=(); [ -n "$envs" ] && read -ra e <<<"$envs"
  if [ "$RUN" = sbatch ]; then
    local flags=(--parsable --job-name="$name" --output="logs/$name.log"); [ -n "$SBATCH_ARGS" ] && flags+=($SBATCH_ARGS)
    [ -n "$deps" ] && flags+=(--dependency="afterok:$deps")
    if [ $DRY = 1 ]; then echo "[dry] env ${e[*]} sbatch ${flags[*]} $script $*" >&2; echo "DRY_$name"; return; fi
    local id; id=$(env "${e[@]}" sbatch "${flags[@]}" "$script" "$@"); echo "submitted $name as job $id (logs/$name.log)" >&2; echo "$id"
  else
    if [ $DRY = 1 ]; then echo "[dry] env ${e[*]} bash $script $*  > logs/$name.log" >&2; echo "bash"; return; fi
    echo "running $name (logs/$name.log)" >&2; env "${e[@]}" bash "$script" "$@" 2>&1 | tee "logs/$name.log"; echo "bash"
  fi
}
# local <description> <command...>  (CPU steps that run in the foreground)
local_run() { local what=$1; shift; if [ $DRY = 1 ]; then echo "[dry] $*" >&2; else echo "== $what" >&2; "$@"; fi; }
# experiment prefix of a model: basename, minus trailing huggingface/ actor/ global_step_N/ components
model_name() { local m=${1%/}; while [[ $(basename "$m") =~ ^(huggingface|actor|global_step_[0-9]+|latest-unsharded-hf)$ ]]; do m=$(dirname "$m"); done; basename "$m"; }
family() {
  [ -n "${FAMILY:-}" ] && { echo "$FAMILY"; return; }
  local m; m=$(echo "$1" | tr 'A-Z' 'a-z')
  case "$m" in *olmo*7b*) echo olmo2_7b;; *olmo*1b*) echo olmo2_1b;; *qwen*0.6b*) echo qwen3_0.6b;; *qwen*1.7b*) echo qwen3_1.7b;;
    *qwen*4b*) echo qwen3_4b;; *) die "cannot infer the model family from '$1'; set FAMILY=olmo2_1b|olmo2_7b|qwen3_0.6b|qwen3_1.7b|qwen3_4b";; esac
}
dataset_arg() { case "$1" in multi|multi_weighted) echo multi_weighted;; triviaqa|triviaqa_new) echo triviaqa_new;;
  gsm8k|mmlu|social_iqa|general_reasoner) echo "$1";; *) die "unknown dataset '$1'";; esac; }

cmd_data() {
  local d=${1:?dataset}; [ "$d" = all ] && { for x in gsm8k mmlu triviaqa social_iqa general_reasoner; do cmd_data $x; done; return; }
  case "$d" in
    gsm8k) local_run "GSM8K -> $DATA_DIR/gsm8k" python data_preprocess/gsm8k.py --local_dir "$DATA_DIR/gsm8k";;
    mmlu) local_run "MMLU -> $DATA_DIR/mmlu_processed" python data_preprocess/mmlu.py --data_path cais/mmlu --local_dir "$DATA_DIR/mmlu_processed";;
    triviaqa) local_run "TriviaQA train -> $DATA_DIR/triviaqa_new" python data_preprocess/qa.py --data_sources triviaqa --local_dir "$DATA_DIR/triviaqa_new"
              local_run "TriviaQA test_1000" python data_preprocess/qa_test.py --data_sources triviaqa --local_dir "$DATA_DIR/triviaqa_new";;
    social_iqa) local_run "Social IQa -> $DATA_DIR/social_iqa" python data_preprocess/social_iqa.py --data_path "$DATA_DIR/social_iqa_raw" --local_dir "$DATA_DIR/social_iqa";;
    general_reasoner) local_run "WebInstruct-verified -> $DATA_DIR/webinstruct-verified" python data_preprocess/general_reasoner.py --local-dir "$DATA_DIR/webinstruct-verified"
              local_run "verifier -> $DATA_DIR/general-reasoner-verifier" huggingface-cli download TIGER-Lab/general-verifier --local-dir "$DATA_DIR/general-reasoner-verifier";;
    *) die "unknown dataset '$d'";;
  esac
}

# cmd_rl <model> <dataset> [NAME=..] [deps] [extra env]; prints the job id. Run dir: checkpoints/<dataset>/<NAME>_grpo_<dataset>
cmd_rl() {
  local model=${1:?model} ds; ds=$(dataset_arg "${2:?dataset}"); local name=${3:-} deps=${4:-} extra=${5:-}
  name=${name#NAME=}; [ -n "$name" ] || name=$(model_name "$model")
  local fam script; fam=$(family "$model")
  if [ "$ds" = general_reasoner ]; then script=scripts/train_rl/grpo_${fam}_general_reasoner.sh
  else case $fam in qwen3_4b) script=scripts/train_rl/grpo_qwen_4b.sh;; *) script=scripts/train_rl/grpo_${fam}.sh;; esac; fi
  [ -f "$script" ] || die "no RL script for family $fam and dataset $ds ($script)"
  echo "RL run dir: checkpoints/$ds/${name}_grpo_${ds}  (rollout_data/<step>.jsonl, validation_data/<step>.jsonl)" >&2
  submit "rl_${name}_${ds}" "$deps" "MODEL_PATH=$model MODEL_NAME=$name $extra" "$script" "$ds"
}
cmd_mine() {
  local run=${1:?run-dir}; run=${run%/}; local step=${2:-last} deps=${3:-}
  echo "queries will be written to $run/queries.txt" >&2
  submit "mine_$(basename "$run")" "$deps" "RUN_DIR=$run STEP=$step" scripts/analysis/mine_queries.sh
}
cmd_retrieve() {   # prints the colon-joined job ids of the three index searches
  local q=${1:?queries.txt} out=${2:?out-name} deps=${3:-} ids="" idx id
  if [ -z "${INFINI_GRAM_INDEX_DIR:-}" ]; then
    [ $DRY = 1 ] && echo "(INFINI_GRAM_INDEX_DIR is unset; retrieval needs the infini-gram indexes $INDEXES, see AGENTS.md)" >&2       || die "INFINI_GRAM_INDEX_DIR is unset: point it at the directory holding the infini-gram indexes ($INDEXES), see AGENTS.md"
  elif [ $DRY = 0 ] && [ ! -d "$INFINI_GRAM_INDEX_DIR" ]; then die "INFINI_GRAM_INDEX_DIR=$INFINI_GRAM_INDEX_DIR does not exist"; fi
  echo "retrieved windows go to infini-gram-outputs/$out/" >&2
  for idx in $INDEXES; do id=$(submit "retrieve_${out}_${idx}" "$deps" "QUERIES_FILE=$q INDEX=$idx OUT=$out" scripts/retrieval/search.sh); ids="${ids:+$ids:}$id"; done
  echo "$ids"
}
cmd_cpt() {   # prints the job id of the training job
  local out=${1:?out-name} model=${2:?model} budget=${3:-35000000} deps=${4:-} name t script
  name=$(model_name "$model")
  case "$(family "$model")" in qwen3_4b|olmo2_7b) script=scripts/cpt/pretrain_4B.sh;; *) script=scripts/cpt/pretrain_1B.sh;; esac
  echo "tokenized corpus: tokenized/$out/merged_indexes_balanced/$budget/; model: checkpoints/$out/${name}_pretrain_${budget}/global_step_*/huggingface" >&2
  t=$(submit "tokenize_${out}_${budget}" "$deps" "TOKEN_BUDGET=$budget MODEL_PATH=$model MODEL_NAME=$name" scripts/cpt/tokenize.sh "$out")
  [ "$t" = bash ] && t=""
  submit "cpt_${out}_${name}_${budget}" "$t" "TOKEN_BUDGET=$budget MODEL_PATH=$model MODEL_NAME=$name" "$script" "$out"
}
cmd_eval() {
  local m=${1:?model} deps="" hf=$1
  if [ -d "$m" ] && ls "$m"/model_world_size_*.pt >/dev/null 2>&1 || [[ $m == */actor ]]; then
    deps=$(submit "merge_$(model_name "$m")" "" "ACTOR_DIR=$m" scripts/eval/merge_hf.sh); [ "$deps" = bash ] && deps=""; hf="$m/huggingface"; fi
  echo "results: <model dir>/*.json (or checkpoints/eval/<id>/ for a Hugging Face id)" >&2
  submit "eval_$(model_name "$m")" "$deps" "MODEL_PATH=$hf" scripts/eval/simple_eval_param.sh
}
cmd_example() {   # the worked example: OLMo2-1B released base on GSM8K, self-mined 35M-token corpus
  local model=${MODEL:-allenai/OLMo-2-0425-1B} name budget=${BUDGET:-35000000} r1 m r2 c out
  name=$(model_name "$model"); out="gsm8k_failure_n5_${name}"
  echo "# 1/6 data" >&2;      cmd_data gsm8k
  echo "# 2/6 RL on the base model" >&2;              r1=$(cmd_rl "$model" gsm8k "NAME=$name"); [ "$r1" = bash ] && r1=""
  echo "# 3/6 mine failure five-grams from its final-step rollouts" >&2
  m=$(cmd_mine "checkpoints/gsm8k/${name}_grpo_gsm8k" last "$r1"); [ "$m" = bash ] && m=""
  echo "# 4/6 retrieve 2000-token windows from the three indexes" >&2
  r2=$(cmd_retrieve "checkpoints/gsm8k/${name}_grpo_gsm8k/queries.txt" "$out" "$m"); [ "$r2" = bash ] && r2=""
  echo "# 5/6 tokenize to $budget tokens and continue pretraining" >&2
  c=$(cmd_cpt "$out" "$model" "$budget" "$r2"); [ "$c" = bash ] && c=""
  echo "# 6/6 RL on the repaired model; compare validation_data/<last step>.jsonl (mean 'score') with the step-2 run" >&2
  cmd_rl "$model" gsm8k "NAME=${name}_pretrain_35MT" "$c" "MODEL_GLOB=checkpoints/$out/${name}_pretrain_${budget}/global_step_*/huggingface" >/dev/null
}

cmd=$1; shift
case "$cmd" in
  data) cmd_data "$@";; rl) cmd_rl "$@" >/dev/null;; mine) cmd_mine "$@" >/dev/null;; retrieve) cmd_retrieve "$@" >/dev/null;;
  cpt) cmd_cpt "$@" >/dev/null;; eval) cmd_eval "$@" >/dev/null;; example) cmd_example;;
  -h|--help|help) usage;; *) usage; die "unknown command '$cmd'";;
esac
