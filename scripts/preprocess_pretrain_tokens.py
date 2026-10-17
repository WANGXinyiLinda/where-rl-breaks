#!/usr/bin/env python3
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Offline pretrain tokenization with optional balanced subfolder sampling."""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

from transformers import AutoTokenizer
from tqdm import tqdm


def _load_pretrain_token_utils():
    utils_path = Path(__file__).resolve().parents[1] / "verl/utils/dataset/pretrain_token_utils.py"
    spec = importlib.util.spec_from_file_location("pretrain_token_utils", utils_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["pretrain_token_utils"] = module
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pre-tokenize pretrain parquet data into mmap-friendly shards.")
    parser.add_argument(
        "--input_dir",
        nargs="+",
        required=True,
        help="One or more root directories containing balance subfolders. "
        "Subfolders with the same name (n-gram query) are merged across roots.",
    )
    parser.add_argument("--output_dir", required=True, help="Directory to write tokenized shards and manifest.")
    parser.add_argument("--tokenizer_path", required=True, help="Tokenizer / model path.")
    parser.add_argument("--max_length", type=int, default=4096, help="Training sequence length.")
    parser.add_argument("--text_key", default="text", help="Parquet column containing raw text.")
    parser.add_argument("--tokenization_batch_size", type=int, default=1000, help="Tokenizer batch size.")
    parser.add_argument("--shard_size", type=int, default=1024, help="Number of sequences per output shard.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--token_budget",
        type=int,
        default=None,
        help="Total trainable token budget. Requires --balance_subfolders.",
    )
    parser.add_argument(
        "--balance_subfolders",
        action="store_true",
        help="Sample an equal trainable-token budget from each subfolder that directly contains parquet files.",
    )
    parser.add_argument(
        "--max_subfolders",
        type=int,
        default=None,
        help="Process only the first N subfolders (useful for quick smoke tests).",
    )
    parser.add_argument(
        "--min_documents",
        type=int,
        default=None,
        help="Discard n-gram subfolders with fewer than this many text rows across all parquet files.",
    )
    parser.add_argument(
        "--max_upsample_repeat_ratio",
        type=float,
        default=1.0,
        help="Maximum upsampling repeats as a fraction of each n-gram's unique sequence count "
        "(e.g. 0.5 allows up to 50%% extra repeats). Unused budget is redistributed to high-token n-grams.",
    )
    parser.add_argument("--trust_remote_code", action="store_true", help="Pass trust_remote_code to the tokenizer.")
    parser.add_argument("--no_progress", action="store_true", help="Disable tqdm progress bars.")
    return parser.parse_args()


def load_tokenizer(tokenizer_path: str, trust_remote_code: bool):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return tokenizer


def main() -> int:
    args = parse_args()
    utils = _load_pretrain_token_utils()
    if args.balance_subfolders and args.token_budget is None:
        raise ValueError("--balance_subfolders requires --token_budget.")
    if args.token_budget is not None and not args.balance_subfolders:
        raise ValueError("--token_budget requires --balance_subfolders.")

    os.makedirs(args.output_dir, exist_ok=True)
    input_dirs = args.input_dir
    subfolders = utils.discover_balance_subfolders(input_dirs)
    discarded_subfolders: dict[str, int] = {}
    if args.min_documents is not None:
        subfolders, discarded_subfolders = utils.filter_subfolders_by_min_documents(
            subfolders, min_documents=args.min_documents
        )
        if discarded_subfolders:
            print(
                f"Discarded {len(discarded_subfolders)} n-gram subfolders "
                f"with < {args.min_documents:,} documents:"
            )
            for name, num_documents in sorted(discarded_subfolders.items()):
                print(f"  - {name}: {num_documents:,} documents")
        if not subfolders:
            raise ValueError(
                f"All subfolders were discarded by --min_documents={args.min_documents}. "
                "Lower the threshold or add more data."
            )
    if args.max_subfolders is not None:
        subfolders = sorted(subfolders, key=lambda s: len(s.parquet_files))[: args.max_subfolders]
        print(f"Quick-test mode: using {len(subfolders)} smallest subfolders")
    if len(input_dirs) == 1:
        print(f"Processing {len(subfolders)} balance subfolders under {input_dirs[0]}")
    else:
        print(f"Processing {len(subfolders)} merged balance subfolders from {len(input_dirs)} input roots:")
        for input_dir in input_dirs:
            print(f"  - {input_dir}")

    tokenizer = load_tokenizer(args.tokenizer_path, trust_remote_code=args.trust_remote_code)
    subfolder_stats: dict[str, dict] = {}
    subfolder_sequences: dict[str, list] = {}
    use_tqdm = not args.no_progress
    balance_config: dict = {}

    base_sequences_per_subfolder = None
    if args.balance_subfolders:
        base_sequences_per_subfolder = (args.token_budget // len(subfolders)) // args.max_length
        if base_sequences_per_subfolder <= 0:
            raise ValueError(
                f"token_budget={args.token_budget} is too small for {len(subfolders)} subfolders "
                f"at max_length={args.max_length}."
            )
        tqdm.write(
            f"Balancing to {args.token_budget:,} total trainable tokens "
            f"({base_sequences_per_subfolder:,} base sequences per subfolder, "
            f"max upsample repeat ratio={args.max_upsample_repeat_ratio:g})."
        )

    raw_subfolder_sequences: dict[str, list] = {}
    subfolder_bar = tqdm(subfolders, desc="Subfolders", unit="folder", disable=not use_tqdm)
    for subfolder_idx, subfolder in enumerate(subfolder_bar):
        subfolder_bar.set_postfix(name=subfolder.name, files=len(subfolder.parquet_files), refresh=False)
        max_sequences = base_sequences_per_subfolder if args.balance_subfolders else None
        sequences, raw_train_tokens = utils.tokenize_subfolder_to_sequences(
            subfolder=subfolder,
            tokenizer=tokenizer,
            max_length=args.max_length,
            text_key=args.text_key,
            tokenization_batch_size=args.tokenization_batch_size,
            max_sequences=max_sequences,
            seed=args.seed + subfolder_idx,
            input_dirs=input_dirs,
            use_tqdm=use_tqdm,
        )
        raw_subfolder_sequences[subfolder.name] = sequences
        subfolder_stats[subfolder.name] = {
            "path": subfolder.path,
            "source_paths": subfolder.source_paths or [subfolder.path],
            "num_documents": utils.count_subfolder_documents(subfolder),
            "num_parquet_files": len(subfolder.parquet_files),
            "raw_train_tokens": raw_train_tokens,
        }

    if args.balance_subfolders:
        unique_counts = {name: len(seqs) for name, seqs in raw_subfolder_sequences.items()}
        raw_token_counts = {name: stats["raw_train_tokens"] for name, stats in subfolder_stats.items()}
        allocations, balance_config = utils.compute_balanced_sequence_allocations(
            unique_counts=unique_counts,
            token_budget=args.token_budget,
            max_length=args.max_length,
            max_upsample_repeat_ratio=args.max_upsample_repeat_ratio,
            raw_train_tokens=raw_token_counts,
        )
        tqdm.write(
            f"Redistributed {balance_config['redistributed_sequences']:,} sequences "
            f"to {len(balance_config['high_token_subfolders'])} high-token n-grams "
            f"(remaining deficit: {balance_config['final_deficit_sequences']:,})."
        )

        for subfolder_idx, subfolder in enumerate(subfolders):
            name = subfolder.name
            target_sequences = allocations[name]
            sequences = raw_subfolder_sequences[name]
            if target_sequences > len(sequences):
                sequences, raw_train_tokens = utils.tokenize_subfolder_to_sequences(
                    subfolder=subfolder,
                    tokenizer=tokenizer,
                    max_length=args.max_length,
                    text_key=args.text_key,
                    tokenization_batch_size=args.tokenization_batch_size,
                    max_sequences=target_sequences,
                    seed=args.seed + subfolder_idx,
                    input_dirs=input_dirs,
                    use_tqdm=use_tqdm,
                )
                subfolder_stats[name]["raw_train_tokens"] = raw_train_tokens

            if target_sequences <= 0:
                if sequences:
                    raise ValueError(f"Subfolder {name} has sequences but zero target allocation.")
                subfolder_sequences[name] = []
                continue

            sequences, balance_stats = utils.sample_sequences_to_budget(
                sequences,
                target_num_sequences=target_sequences,
                seed=args.seed + subfolder_idx,
            )
            selected_train_tokens = len(sequences) * args.max_length
            subfolder_sequences[name] = sequences
            subfolder_stats[name].update(
                {
                    "selected_sequences": len(sequences),
                    "selected_train_tokens": selected_train_tokens,
                    "allocated_sequences": target_sequences,
                    **balance_stats,
                }
            )
            summary = (
                f"[{subfolder_idx + 1}/{len(subfolders)}] {name}: "
                f"raw={subfolder_stats[name]['raw_train_tokens']:,} -> "
                f"selected={selected_train_tokens:,} trainable tokens "
                f"({len(sequences):,}/{target_sequences:,} sequences)"
            )
            if balance_stats.get("upsampled"):
                summary += (
                    f" [UPSAMPLED: {balance_stats['unique_sequences']:,} unique seqs, "
                    f"+{balance_stats['upsample_repeats']:,} repeats]"
                )
            if target_sequences > base_sequences_per_subfolder:
                summary += f" [+{target_sequences - base_sequences_per_subfolder:,} redistributed]"
            elif target_sequences < base_sequences_per_subfolder:
                summary += f" [capped from {base_sequences_per_subfolder:,} base]"
            tqdm.write(summary)
    else:
        for subfolder_idx, subfolder in enumerate(subfolders):
            name = subfolder.name
            sequences = raw_subfolder_sequences[name]
            selected_train_tokens = len(sequences) * args.max_length
            subfolder_sequences[name] = sequences
            subfolder_stats[name].update(
                {
                    "selected_sequences": len(sequences),
                    "selected_train_tokens": selected_train_tokens,
                }
            )
            tqdm.write(
                f"[{subfolder_idx + 1}/{len(subfolders)}] {name}: "
                f"raw={subfolder_stats[name]['raw_train_tokens']:,} -> "
                f"selected={selected_train_tokens:,} trainable tokens "
                f"({len(sequences):,} sequences)"
            )

    if args.balance_subfolders:
        final_sequences = utils.interleave_balanced_sequences(subfolder_sequences, seed=args.seed)
    else:
        final_sequences = [sequence for sequences in subfolder_sequences.values() for sequence in sequences]

    shard_paths = utils.write_sequence_shards(
        final_sequences, args.output_dir, shard_size=args.shard_size, use_tqdm=use_tqdm
    )
    total_train_tokens = len(final_sequences) * args.max_length
    manifest_path = utils.save_manifest(
        args.output_dir,
        max_length=args.max_length,
        tokenizer_path=args.tokenizer_path,
        text_key=args.text_key,
        total_sequences=len(final_sequences),
        total_train_tokens=total_train_tokens,
        balance_subfolders=args.balance_subfolders,
        token_budget=args.token_budget,
        subfolder_stats=subfolder_stats,
        shard_paths=shard_paths,
        input_dirs=input_dirs,
        min_documents=args.min_documents,
        discarded_subfolders=discarded_subfolders,
        balance_config=balance_config or None,
    )
    print(f"Wrote {len(final_sequences):,} sequences ({total_train_tokens:,} trainable tokens) to {args.output_dir}")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
