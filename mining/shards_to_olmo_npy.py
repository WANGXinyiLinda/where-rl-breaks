#!/usr/bin/env python3
"""Convert verl offline-tokenized shards (rows of max_length+1 tokens, consecutive rows form one
token stream) into OLMo-trainer memmap files: raw uint32 token streams with a .npy extension and no
header, as produced by `dolma tokens`. Used to feed the random-document replay corpus (tokenized
with the OLMo-2 tokenizer) into the stage-1 insertion pipeline.

Usage: python mining/shards_to_olmo_npy.py --tokenized tokenized/random_olmomix_1B_olmo2/merged_indexes_balanced/1000000000 \
           --out $OLMO_DIR/data/random_olmomix --tokens_per_file 100000000
"""
import argparse, json, os
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('--tokenized', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--tokens_per_file', type=int, default=100_000_000)
a = ap.parse_args()
m = json.load(open(os.path.join(a.tokenized, 'manifest.json')))
L = m['max_length']; rows_per_file = a.tokens_per_file // L
os.makedirs(a.out, exist_ok=True)
buf = []; n_buf = 0; k = 0; total = 0; vmax = 0
def flush():
    global buf, n_buf, k, total
    if not buf: return
    arr = np.concatenate(buf).astype(np.uint32); arr.tofile(os.path.join(a.out, f'random_{k:02d}.npy'))
    total += arr.size; print(f'  wrote random_{k:02d}.npy: {arr.size:,} tokens', flush=True); k += 1; buf = []; n_buf = 0
for rel in m['shards']:
    s = np.load(os.path.join(a.tokenized, rel), mmap_mode='r')
    vmax = max(vmax, int(s.max()))
    for i in range(0, s.shape[0], 256):
        chunk = np.asarray(s[i:i + 256, :L]).ravel(); buf.append(chunk); n_buf += chunk.size // L
        if n_buf >= rows_per_file: flush()
flush()
json.dump({'source': a.tokenized, 'tokenizer_path': m.get('tokenizer_path'), 'files': k, 'tokens': total, 'max_token_id': vmax}, open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1)
print(f'done: {total:,} tokens in {k} files, max token id {vmax} -> {a.out}')
