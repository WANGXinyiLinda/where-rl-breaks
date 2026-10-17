#!/bin/bash
#SBATCH --job-name=mine_queries
#SBATCH --output=logs/%x.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#
# Mine failure n-grams from one RL run's training rollouts (mining/mine_patterns.py with the paper's flags) and
# write the lowest-accuracy spans as a retrieval query list.
# Env: RUN_DIR (checkpoints/<project>/<run>, must contain rollout_data/<step>.jsonl), STEP (default: last step),
#      N (n-gram length, default 5), TOP (queries to keep, default 16), MIN_COUNT (support, default 20).
# Writes ${RUN_DIR}/patterns_n${N}-${N}_step${STEP}*.json (every n-gram with count and accuracy) and
# ${RUN_DIR}/queries_step${STEP}.txt + ${RUN_DIR}/queries.txt (one query per line).
set -e
cd "${VERL_DIR:?source scripts/env.sh first}"
RUN_DIR=${RUN_DIR:?set RUN_DIR=checkpoints/<project>/<run>}; RUN_DIR=${RUN_DIR%/}
N=${N:-5}; TOP=${TOP:-16}; MIN_COUNT=${MIN_COUNT:-20}
if [ -z "${STEP:-}" ] || [ "$STEP" = last ]; then
  STEP=$(ls "$RUN_DIR"/rollout_data/*.jsonl 2>/dev/null | sed 's#.*/##; s#\.jsonl$##' | grep -E '^[0-9]+$' | sort -n | tail -1)
  [ -n "$STEP" ] || { echo "ERROR: no rollout_data/<step>.jsonl in $RUN_DIR"; exit 1; }
fi
echo "mining ${N}-grams from $RUN_DIR/rollout_data/${STEP}.jsonl"
python mining/mine_patterns.py \
    --checkpoint_dir "$RUN_DIR" --split train --step "$STEP" \
    --n_min "$N" --n_max "$N" --min_pattern_size 1 --max_pattern_size 1 \
    --min_support 0.001 --min_count "$MIN_COUNT" --top_k_items 1000 --top_m_merge 1000 \
    --filter_ngrams --merge_similar --similarity_threshold 0.9 --common_span_merge \
    --analyze_validation --validation_k 5 --question_field input --top_k 40
python - "$RUN_DIR" "$N" "$STEP" "$TOP" "$MIN_COUNT" <<'PY'
import glob, json, os, sys
run, n, step, top, min_count = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
files = sorted(glob.glob(f"{run}/patterns_n{n}-{n}_step{step}*.json"), key=os.path.getmtime)
files = [f for f in files if not f.endswith(("_merge_groups.json", "_common_span_groups.json"))]
if not files: sys.exit(f"no patterns_n{n}-{n}_step{step}*.json in {run}")
data = json.load(open(files[-1], encoding="utf-8"))
buckets = list(data.get("patterns", {}).values()) + [v for k, v in data.items() if k.startswith("size_")]
rows = [e for bucket in buckets for e in bucket if isinstance(e, dict)]
rows = [e for e in rows if e.get("count", 0) >= min_count]
rows.sort(key=lambda e: (e.get("accuracy", 1.0), -e.get("count", 0)))
seen, queries = set(), []
for e in rows:
    q = " ".join(e["pattern"]) if isinstance(e.get("pattern"), list) else str(e.get("pattern"))
    q = q.strip()
    if q and q.lower() not in seen:
        seen.add(q.lower()); queries.append(q)
    if len(queries) >= top: break
out = f"{run}/queries_step{step}.txt"
open(out, "w", encoding="utf-8").write("\n".join(queries) + "\n")
open(f"{run}/queries.txt", "w", encoding="utf-8").write("\n".join(queries) + "\n")
print(f"{len(queries)} queries from {files[-1]}")
for q, e in zip(queries, rows): print(f"  a(g)={e.get('accuracy', 0):.3f} count={e.get('count', 0)}  {q}")
print(f"queries: {out}  (also {run}/queries.txt)")
PY
