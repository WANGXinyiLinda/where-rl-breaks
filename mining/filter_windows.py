#!/usr/bin/env python3
"""Build the two content-ablation corpora from an existing infini-gram retrieval directory.

  trigger-only : each retrieved window is cut shortly after the query match (left context + trigger +
                 `--tail` characters), so the model sees the trigger but never the continuation.
  traversal    : keep only windows in which a resolution marker follows the trigger within `--horizon`
                 characters (the window itself is kept intact).

Input layout (as written by mining/search.py):
  <src_root>/<index_dir>/<sanitized_query>/*.parquet   with columns [text, metadata]
Output: the same layout under <dst_root>, parquet with the same columns.

Usage:
  python mining/filter_windows.py --src infini-gram-outputs/gsm8k_zero_accuracy_after_grpo_olmo2_1b_base_n5 \
      --dst infini-gram-outputs/gsm8k_n5_triggeronly --mode triggeronly --workers 8
"""
import argparse, glob, json, os, re, sys
from multiprocessing import Pool
import pandas as pd

RESOLUTION = re.compile(
    r"(the (correct|right|actual) (answer|total|value|number|count|result)|so the (answer|total|result) is|"
    r"the answer is|therefore,? (the|we|it|there)|thus,? (the|we|it)|hence,? (the|we)|which (gives|means|leaves)|"
    r"(i|we) (corrected|fixed|recalculated|realized)|in total|altogether|=\s*\$?\d)", re.I)

def sanitize(name):
    return re.sub(r'[<>:"/\\|?*\s]', '_', name).strip('_')[:100]

def process(args):
    src_file, dst_file, query, mode, tail, horizon = args
    df = pd.read_parquet(src_file)
    keep_rows = []
    ql = query.lower()
    for txt, meta in zip(df['text'].astype(str), df['metadata']):
        i = txt.find(query)
        if i < 0:
            i = txt.lower().find(ql)
        if i < 0:
            continue
        end = i + len(query)
        if mode == 'triggeronly':
            keep_rows.append((txt[: end + tail], meta))
        else:
            if RESOLUTION.search(txt[end: end + horizon]):
                keep_rows.append((txt, meta))
    os.makedirs(os.path.dirname(dst_file), exist_ok=True)
    if keep_rows:
        pd.DataFrame(keep_rows, columns=['text', 'metadata']).to_parquet(dst_file, index=False)
    return src_file, len(df), len(keep_rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True); ap.add_argument('--dst', required=True)
    ap.add_argument('--mode', choices=['triggeronly', 'traversal'], required=True)
    ap.add_argument('--tail', type=int, default=200, help='chars kept after the trigger in triggeronly mode')
    ap.add_argument('--horizon', type=int, default=1500, help='chars after the trigger searched for a resolution')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    queries = json.load(open(os.path.join(a.src, 'config.json')))['queries']
    q_by_dir = {sanitize(q): q for q in queries}
    jobs = []
    for index_dir in sorted(d for d in os.listdir(a.src) if os.path.isdir(os.path.join(a.src, d))):
        for qdir in sorted(os.listdir(os.path.join(a.src, index_dir))):
            if qdir not in q_by_dir:
                print(f'skip unknown query dir {index_dir}/{qdir}', file=sys.stderr); continue
            for f in sorted(glob.glob(os.path.join(a.src, index_dir, qdir, '*.parquet'))):
                jobs.append((f, os.path.join(a.dst, index_dir, qdir, os.path.basename(f)), q_by_dir[qdir], a.mode, a.tail, a.horizon))
    print(f'{len(jobs)} parquet files, {len(queries)} queries, mode={a.mode}')
    per_query = {}
    with Pool(a.workers) as pool:
        for src_file, n, k in pool.imap_unordered(process, jobs, chunksize=4):
            qdir = src_file.split('/')[-2]
            t = per_query.setdefault(qdir, [0, 0]); t[0] += n; t[1] += k
    os.makedirs(a.dst, exist_ok=True)
    json.dump({'queries': queries, 'mode': a.mode, 'tail': a.tail, 'horizon': a.horizon, 'source': a.src,
               'per_query_rows_in_out': per_query}, open(os.path.join(a.dst, 'config.json'), 'w'), indent=2)
    for q, (n, k) in sorted(per_query.items(), key=lambda kv: -kv[1][0]):
        print(f'{q:45s} rows {n:8d} -> kept {k:8d} ({100*k/max(1,n):5.1f}%)')

if __name__ == '__main__':
    main()
