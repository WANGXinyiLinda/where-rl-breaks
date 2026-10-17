#!/usr/bin/env python3
"""Sample random documents from a local infini-gram index (random-text CPT control).

Documents are drawn uniformly over the occurrences of a very common token (default " the"),
i.e. approximately length-weighted uniform over the corpus, and extracted with the same
max_disp_len window as mining/search.py. Output layout matches search.py so that
scripts/cpt/tokenize.sh can consume it:
  <out>/<sanitized index>/random/random_docs_<k>.parquet   (columns: text, metadata)

Usage: python mining/sample_random_docs.py --index ${INFINI_GRAM_INDEX_DIR}/dolmino-mix-1124 \
           --out infini-gram-outputs/random_olmomix_1B --num_docs 250000 --workers 8
"""
import argparse, json, os, random, re
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from infini_gram.engine import InfiniGramEngine
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument('--index', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--num_docs', type=int, default=250000); ap.add_argument('--anchor', default=' the')
ap.add_argument('--max_disp_len', type=int, default=2000); ap.add_argument('--workers', type=int, default=8)
ap.add_argument('--shard_docs', type=int, default=10000); ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
random.seed(a.seed)
tok = AutoTokenizer.from_pretrained('meta-llama/Llama-2-7b-hf', add_bos_token=False, add_eos_token=False)
engine = InfiniGramEngine(index_dir=a.index, eos_token_id=tok.eos_token_id)
ids = tok.encode(a.anchor, add_special_tokens=False)
found = engine.find(input_ids=ids)
segs = found['segment_by_shard']  # list of (start, end) per shard
total = sum(e - s for s, e in segs)
print(f'anchor {a.anchor!r}: {total:,} occurrences over {len(segs)} shards')
# sample (shard, rank) pairs proportionally to shard size
picks = []
for _ in range(a.num_docs):
    r = random.randrange(total)
    for s_idx, (s, e) in enumerate(segs):
        if r < e - s: picks.append((s_idx, s + r)); break
        r -= e - s
out_dir = os.path.join(a.out, re.sub(r'[<>:"/\\|?*\s]', '_', a.index).strip('_')[:100], 'random')
os.makedirs(out_dir, exist_ok=True)
def fetch(p):
    s_idx, rank = p
    res = engine.get_doc_by_rank(s=s_idx, rank=rank, max_disp_len=a.max_disp_len)
    return tok.decode(res['token_ids']), json.dumps({'shard': s_idx, 'rank': rank, 'doc_ix': res.get('doc_ix'), 'metadata': res.get('metadata')})
seen = set(); rows = []; k = 0; n_written = 0
with ThreadPoolExecutor(a.workers) as ex:
    for i, (text, meta) in enumerate(ex.map(fetch, picks, chunksize=64)):
        h = hash(text[:512])
        if h in seen: continue
        seen.add(h); rows.append((text, meta))
        if len(rows) >= a.shard_docs:
            pd.DataFrame(rows, columns=['text', 'metadata']).to_parquet(os.path.join(out_dir, f'random_docs_{k}.parquet'), index=False)
            n_written += len(rows); rows = []; k += 1
            print(f'  wrote shard {k}, {n_written:,} docs ({i+1:,}/{len(picks):,} fetched)', flush=True)
if rows:
    pd.DataFrame(rows, columns=['text', 'metadata']).to_parquet(os.path.join(out_dir, f'random_docs_{k}.parquet'), index=False); n_written += len(rows)
json.dump({'queries': ['random'], 'indexes': [a.index], 'anchor': a.anchor, 'num_docs': a.num_docs, 'written': n_written, 'max_disp_len': a.max_disp_len},
          open(os.path.join(a.out, 'config.json'), 'w'), indent=2)
print(f'done: {n_written:,} unique documents -> {out_dir}')
