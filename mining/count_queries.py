#!/usr/bin/env python3
"""Count occurrences of query strings in local infini-gram indexes (for the frequency appendix).

Usage: python mining/count_queries.py --index ${INFINI_GRAM_INDEX_DIR}/dolmino-mix-1124 \
           --lists failure=data/queries/queries_gsm8k_zero_accuracy_after_grpo_olmo2_1b_base_n5.txt \
                   high_acc=data/queries/queries_gsm8k_high_acc.txt --out counts_dolmino.json
"""
import argparse, json, statistics
from infini_gram.engine import InfiniGramEngine
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument('--index', required=True); ap.add_argument('--lists', nargs='+', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained('meta-llama/Llama-2-7b-hf', add_bos_token=False, add_eos_token=False)
engine = InfiniGramEngine(index_dir=a.index, eos_token_id=tok.eos_token_id)
res = {'index': a.index, 'lists': {}}
for spec in a.lists:
    name, path = spec.split('=', 1)
    qs = [l.rstrip('\n') for l in open(path) if l.strip()]
    if not qs:
        print(f'[{name}] empty list, skipped'); continue
    counts = {}
    for q in qs:
        ids = tok.encode(q, add_special_tokens=False)
        r = engine.count(input_ids=ids)
        counts[q] = r['count'] if isinstance(r, dict) else int(r)
    vals = list(counts.values())
    res['lists'][name] = {'counts': counts, 'median': statistics.median(vals), 'mean': statistics.mean(vals), 'min': min(vals), 'max': max(vals)}
    print(f"[{name}] n={len(vals)} median={statistics.median(vals):,.0f} mean={statistics.mean(vals):,.0f} min={min(vals):,} max={max(vals):,}")
    for q, c in sorted(counts.items(), key=lambda kv: -kv[1]): print(f"   {c:12,d}  {q!r}")
json.dump(res, open(a.out, 'w'), indent=2)
