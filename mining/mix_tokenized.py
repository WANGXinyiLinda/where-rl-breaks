#!/usr/bin/env python3
"""Build a replay-mix CPT corpus from two offline-tokenized shard dirs (same tokenizer).

Takes every sequence of --targeted (e.g. the 35M failure-n-gram corpus) plus a seeded random
subset of --replay (e.g. random Olmo-mix documents) so that the total is --total sequences, shuffles
them together and writes shard_*.npy + manifest.json in the layout of scripts/preprocess_pretrain_tokens.py,
so scripts/cpt/pretrain_*.sh can train on it via TOKENIZED_DIR.

Usage: python mining/mix_tokenized.py --targeted tokenized/A/merged_indexes_balanced/35000000 \
           --replay tokenized/random_olmomix_1B/merged_indexes_balanced/1000000000 --total 244140 --out tokenized/mix/... 
"""
import argparse, json, os, random
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--targeted', required=True); ap.add_argument('--replay', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--total', type=int, default=244140, help='total sequences (244,140 x 4096 = 1B trainable tokens)')
ap.add_argument('--shard_size', type=int, default=1024); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--targeted_seqs', type=int, default=0, help='use a seeded random subset of this many targeted sequences (0 = all)')
a = ap.parse_args()

def load(d):
    m = json.load(open(os.path.join(d, 'manifest.json')))
    shards = [np.load(os.path.join(d, p), mmap_mode='r') for p in m['shards']]
    return m, shards, [(i, r) for i, s in enumerate(shards) for r in range(s.shape[0])]

mt, st, it = load(a.targeted); mr, sr, ir = load(a.replay)
assert mt['sequence_length'] == mr['sequence_length'], 'sequence length mismatch'
if os.path.basename(mt.get('tokenizer_path', '')) != os.path.basename(mr.get('tokenizer_path', '')):
    raise SystemExit(f"tokenizer mismatch: {mt.get('tokenizer_path')} vs {mr.get('tokenizer_path')}")
rng0 = random.Random(a.seed + 1)
if a.targeted_seqs and a.targeted_seqs < len(it): it = rng0.sample(it, a.targeted_seqs)
n_rep = a.total - len(it)
assert 0 < n_rep <= len(ir), f'need {n_rep} replay sequences, have {len(ir)}'
rng = random.Random(a.seed)
rows = [('t', i, r) for i, r in it] + [('r', i, r) for i, r in rng.sample(ir, n_rep)]
rng.shuffle(rows)
os.makedirs(a.out, exist_ok=True)
shard_names = []; L = mt['sequence_length']
for k in range(0, len(rows), a.shard_size):
    chunk = rows[k:k + a.shard_size]
    arr = np.empty((len(chunk), L), dtype=np.int32)
    for j, (src, i, r) in enumerate(chunk):
        arr[j] = (st if src == 't' else sr)[i][r]
    name = f'shard_{len(shard_names):06d}.npy'; np.save(os.path.join(a.out, name), arr); shard_names.append(name)
    if len(shard_names) % 40 == 0: print(f'  {k + len(chunk):,}/{len(rows):,} sequences', flush=True)
manifest = {'max_length': mt['max_length'], 'sequence_length': L, 'tokenizer_path': mt.get('tokenizer_path'), 'text_key': mt.get('text_key', 'text'),
            'total_sequences': len(rows), 'total_train_tokens': len(rows) * mt['max_length'], 'mix': {'targeted_dir': a.targeted, 'targeted_sequences': len(it),
            'replay_dir': a.replay, 'replay_sequences': n_rep, 'seed': a.seed}, 'shards': shard_names}
json.dump(manifest, open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1)
print(f'wrote {len(rows):,} sequences ({len(it):,} targeted + {n_rep:,} replay) in {len(shard_names)} shards -> {a.out}')
