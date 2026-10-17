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
"""Utilities for offline pretrain tokenization and balanced subfolder sampling."""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import PreTrainedTokenizer

MANIFEST_FILENAME = "manifest.json"
SHARD_FILENAME_TEMPLATE = "shard_{:06d}.npy"


@dataclass
class SubfolderInfo:
    name: str
    path: str
    parquet_files: list[str]
    source_paths: list[str] | None = None
    parquet_files_by_input_dir: dict[str, list[str]] | None = None


def _discover_balance_subfolders_single(input_dir: str) -> list[SubfolderInfo]:
    """Find leaf directories that directly contain parquet files under one root."""
    input_path = Path(input_dir)
    if not input_path.is_dir():
        raise ValueError(f"input_dir is not a directory: {input_dir}")

    direct_parquet_files = sorted(str(p) for p in input_path.glob("*.parquet"))
    if direct_parquet_files:
        return [
            SubfolderInfo(
                name=input_path.name,
                path=str(input_path),
                parquet_files=direct_parquet_files,
                source_paths=[str(input_path)],
                parquet_files_by_input_dir={input_dir: direct_parquet_files},
            )
        ]

    subfolders: list[SubfolderInfo] = []
    for child in sorted(input_path.iterdir()):
        if not child.is_dir():
            continue
        parquet_files = sorted(str(p) for p in child.glob("*.parquet"))
        if parquet_files:
            subfolders.append(
                SubfolderInfo(
                    name=child.name,
                    path=str(child),
                    parquet_files=parquet_files,
                    source_paths=[str(child)],
                    parquet_files_by_input_dir={input_dir: parquet_files},
                )
            )

    if subfolders:
        return subfolders

    # Fall back to one level deeper (e.g. index dir -> query subfolders).
    for child in sorted(input_path.iterdir()):
        if not child.is_dir():
            continue
        for grandchild in sorted(child.iterdir()):
            if not grandchild.is_dir():
                continue
            parquet_files = sorted(str(p) for p in grandchild.glob("*.parquet"))
            if parquet_files:
                rel_name = f"{child.name}/{grandchild.name}"
                subfolders.append(
                    SubfolderInfo(
                        name=rel_name,
                        path=str(grandchild),
                        parquet_files=parquet_files,
                        source_paths=[str(grandchild)],
                        parquet_files_by_input_dir={input_dir: parquet_files},
                    )
                )

    if not subfolders:
        raise ValueError(f"No subfolders with parquet files found under: {input_dir}")
    return subfolders


def discover_balance_subfolders(input_dirs: str | list[str]) -> list[SubfolderInfo]:
    """Find balance subfolders, merging parquet files for the same n-gram across roots."""
    if isinstance(input_dirs, str):
        input_dirs = [input_dirs]

    if not input_dirs:
        raise ValueError("At least one input_dir is required.")

    merged: dict[str, SubfolderInfo] = {}
    for input_dir in input_dirs:
        for subfolder in _discover_balance_subfolders_single(input_dir):
            if subfolder.name in merged:
                existing = merged[subfolder.name]
                source_paths = list(existing.source_paths or [existing.path])
                source_paths.extend(subfolder.source_paths or [subfolder.path])
                files_by_input_dir = dict(existing.parquet_files_by_input_dir or {})
                for root, files in (subfolder.parquet_files_by_input_dir or {}).items():
                    files_by_input_dir[root] = files_by_input_dir.get(root, []) + files
                merged[subfolder.name] = SubfolderInfo(
                    name=subfolder.name,
                    path=existing.path,
                    parquet_files=existing.parquet_files + subfolder.parquet_files,
                    source_paths=source_paths,
                    parquet_files_by_input_dir=files_by_input_dir,
                )
            else:
                merged[subfolder.name] = subfolder

    if not merged:
        raise ValueError(f"No subfolders with parquet files found under: {input_dirs}")
    return [merged[name] for name in sorted(merged)]


def count_subfolder_documents(subfolder: SubfolderInfo) -> int:
    """Count total text rows across all parquet files in a subfolder."""
    import pyarrow.parquet as pq

    total = 0
    for parquet_path in subfolder.parquet_files:
        total += pq.ParquetFile(parquet_path).metadata.num_rows
    return total


def filter_subfolders_by_min_documents(
    subfolders: list[SubfolderInfo],
    min_documents: int,
) -> tuple[list[SubfolderInfo], dict[str, int]]:
    """Drop n-gram subfolders with fewer than min_documents text rows."""
    kept: list[SubfolderInfo] = []
    discarded: dict[str, int] = {}
    for subfolder in subfolders:
        num_documents = count_subfolder_documents(subfolder)
        if num_documents < min_documents:
            discarded[subfolder.name] = num_documents
        else:
            kept.append(subfolder)
    return kept, discarded


def ordered_parquet_files_by_input_dirs(
    subfolder: SubfolderInfo,
    input_dirs: list[str],
    seed: int,
) -> list[str]:
    """Return parquet files in input_dir order, with files shuffled uniformly within each root."""
    rng = random.Random(seed)
    files_by_input_dir = subfolder.parquet_files_by_input_dir
    if not files_by_input_dir:
        shuffled = list(subfolder.parquet_files)
        rng.shuffle(shuffled)
        return shuffled

    ordered_files: list[str] = []
    for input_dir in input_dirs:
        files = list(files_by_input_dir.get(input_dir, []))
        rng.shuffle(files)
        ordered_files.extend(files)
    return ordered_files


def _group_selected_parquet_files_by_input_dir(
    parquet_files: list[str],
    files_by_input_dir: dict[str, list[str]],
    input_dirs: list[str],
) -> list[tuple[str, list[str]]]:
    """Preserve input_dir order while grouping a selected file list back into roots."""
    file_to_dir: dict[str, str] = {}
    for input_dir in input_dirs:
        for path in files_by_input_dir.get(input_dir, []):
            file_to_dir[path] = input_dir

    groups: list[tuple[str, list[str]]] = []
    current_dir: str | None = None
    current_files: list[str] = []
    for path in parquet_files:
        dir_key = file_to_dir.get(path, "")
        if dir_key != current_dir:
            if current_files:
                groups.append((current_dir or "", current_files))
            current_dir = dir_key
            current_files = [path]
        else:
            current_files.append(path)
    if current_files:
        groups.append((current_dir or "", current_files))
    return groups


def _series_to_item(value):
    while isinstance(value, pd.Series | np.ndarray) and len(value) == 1:
        value = value[0]
    return value


def extract_texts_from_parquet(
    parquet_path: str,
    text_key: str | list[str],
    text_dict_keys: list[str] | None = None,
) -> list[str]:
    text_key = text_key if isinstance(text_key, list | tuple) else [text_key]
    text_dict_keys = text_dict_keys or []
    dataframe = pd.read_parquet(parquet_path, columns=text_key)
    texts = dataframe[text_key]
    for key in text_dict_keys:
        texts = texts.apply(lambda x: _series_to_item(x)[key], axis=1)  # noqa: B023
    if isinstance(texts, pd.DataFrame):
        if texts.shape[1] == 1:
            texts = texts.iloc[:, 0]
        else:
            texts = texts.squeeze()
    if isinstance(texts, str):
        return [texts]
    return texts.tolist()


def add_pretrain_special_tokens(text: str, tokenizer: PreTrainedTokenizer) -> str:
    processed_text = text
    if getattr(tokenizer, "bos_token", None) is not None:
        processed_text = tokenizer.bos_token + processed_text
    if getattr(tokenizer, "eos_token", None) is not None:
        processed_text = processed_text + tokenizer.eos_token
    return processed_text


def iter_packed_sequences_from_texts(
    texts: list[str],
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    tokenization_batch_size: int = 1000,
) -> Iterator[np.ndarray]:
    """Tokenize texts and yield packed sequences of shape (max_length + 1,)."""
    buffer: list[int] = []

    def flush_buffer() -> Iterator[np.ndarray]:
        nonlocal buffer
        while len(buffer) >= max_length + 1:
            chunk = np.asarray(buffer[: max_length + 1], dtype=np.int32)
            yield chunk
            buffer = buffer[max_length:]

    for start in range(0, len(texts), tokenization_batch_size):
        batch_texts = [add_pretrain_special_tokens(text, tokenizer) for text in texts[start : start + tokenization_batch_size]]
        tokenized = tokenizer.batch_encode_plus(
            batch_texts,
            return_attention_mask=False,
            return_token_type_ids=False,
            add_special_tokens=False,
        )
        for token_ids in tokenized["input_ids"]:
            buffer.extend(token_ids)
            yield from flush_buffer()

    # Drop remainder, matching PretrainDataset.group_texts behavior.


def estimate_sequences_in_parquet(
    parquet_path: str,
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_key: str | list[str],
    text_dict_keys: list[str] | None,
    tokenization_batch_size: int,
) -> int:
    texts = extract_texts_from_parquet(parquet_path, text_key=text_key, text_dict_keys=text_dict_keys)
    count = 0
    for _ in iter_packed_sequences_from_texts(
        texts[: min(len(texts), tokenization_batch_size)],
        tokenizer=tokenizer,
        max_length=max_length,
        tokenization_batch_size=tokenization_batch_size,
    ):
        count += 1
    return max(count, 1)


def select_parquet_files_for_budget(
    subfolder: SubfolderInfo,
    input_dirs: list[str],
    target_num_sequences: int,
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_key: str | list[str],
    text_dict_keys: list[str] | None,
    tokenization_batch_size: int,
    seed: int,
    oversample_factor: int = 4,
) -> list[str]:
    """Select a prefix of parquet files likely sufficient for the target budget.

    Files follow input_dir order; within each root they are uniformly shuffled.
    """
    parquet_files = ordered_parquet_files_by_input_dirs(subfolder, input_dirs, seed=seed)
    if not parquet_files:
        return parquet_files
    if len(parquet_files) <= 32:
        return parquet_files

    est_sequences_per_file = estimate_sequences_in_parquet(
        parquet_files[0],
        tokenizer=tokenizer,
        max_length=max_length,
        text_key=text_key,
        text_dict_keys=text_dict_keys,
        tokenization_batch_size=tokenization_batch_size,
    )
    files_needed = min(
        len(parquet_files),
        max(1, (target_num_sequences * oversample_factor + est_sequences_per_file - 1) // est_sequences_per_file),
    )
    return parquet_files[:files_needed]


def iter_subfolder_packed_sequences(
    subfolder: SubfolderInfo,
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_key: str | list[str],
    text_dict_keys: list[str] | None = None,
    tokenization_batch_size: int = 1000,
    seed: int = 42,
    target_num_sequences: int | None = None,
    input_dirs: list[str] | None = None,
    use_tqdm: bool = True,
) -> Iterator[np.ndarray]:
    """Stream packed sequences from parquet files in a subfolder."""
    rng = random.Random(seed)
    input_dirs = input_dirs or []
    if target_num_sequences is None:
        parquet_files = ordered_parquet_files_by_input_dirs(subfolder, input_dirs, seed=seed)
    else:
        parquet_files = select_parquet_files_for_budget(
            subfolder=subfolder,
            input_dirs=input_dirs,
            target_num_sequences=target_num_sequences,
            tokenizer=tokenizer,
            max_length=max_length,
            text_key=text_key,
            text_dict_keys=text_dict_keys,
            tokenization_batch_size=tokenization_batch_size,
            seed=seed,
        )

    files_by_input_dir = subfolder.parquet_files_by_input_dir or {}
    if files_by_input_dir and input_dirs:
        dir_groups = _group_selected_parquet_files_by_input_dir(parquet_files, files_by_input_dir, input_dirs)
    else:
        dir_groups = [("", parquet_files)]

    num_sequences = 0
    for input_dir, group_files in dir_groups:
        desc = f"  {subfolder.name}"
        if input_dir:
            desc = f"{desc} ({Path(input_dir).name})"
        parquet_iter = tqdm(
            group_files,
            desc=desc,
            unit="file",
            leave=False,
            disable=not use_tqdm,
        )
        texts: list[str] = []
        for parquet_file in parquet_iter:
            texts.extend(extract_texts_from_parquet(parquet_file, text_key=text_key, text_dict_keys=text_dict_keys))
        rng.shuffle(texts)
        for sequence in iter_packed_sequences_from_texts(
            texts,
            tokenizer=tokenizer,
            max_length=max_length,
            tokenization_batch_size=tokenization_batch_size,
        ):
            num_sequences += 1
            if use_tqdm:
                parquet_iter.set_postfix(seqs=num_sequences, refresh=False)
            yield sequence


def reservoir_sample_sequences(
    sequences: Iterator[np.ndarray],
    target_num_sequences: int,
    seed: int = 42,
    use_tqdm: bool = True,
) -> tuple[list[np.ndarray], int]:
    """Reservoir-sample a stream down to target size; count all seen trainable tokens."""
    rng = random.Random(seed)
    reservoir: list[np.ndarray] = []
    seen_sequences = 0
    seen_train_tokens = 0
    max_length = None

    pbar = tqdm(
        desc="  reservoir",
        unit="seq",
        mininterval=1.0,
        disable=not use_tqdm,
    )
    for sequence in sequences:
        if max_length is None:
            max_length = len(sequence) - 1
        seen_sequences += 1
        seen_train_tokens += max_length
        if len(reservoir) < target_num_sequences:
            reservoir.append(sequence)
        else:
            replace_idx = rng.randint(0, seen_sequences - 1)
            if replace_idx < target_num_sequences:
                reservoir[replace_idx] = sequence
        pbar.update(1)
        pbar.set_postfix(kept=len(reservoir), seen_tokens=f"{seen_train_tokens:,}", refresh=False)
    pbar.close()

    return reservoir, seen_train_tokens


def tokenize_subfolder_to_sequences(
    subfolder: SubfolderInfo,
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_key: str | list[str],
    text_dict_keys: list[str] | None = None,
    tokenization_batch_size: int = 1000,
    max_sequences: int | None = None,
    seed: int = 42,
    input_dirs: list[str] | None = None,
    use_tqdm: bool = True,
) -> tuple[list[np.ndarray], int]:
    """Stream-tokenize one subfolder and optionally reservoir-sample to max_sequences."""
    sequence_stream = iter_subfolder_packed_sequences(
        subfolder=subfolder,
        tokenizer=tokenizer,
        max_length=max_length,
        text_key=text_key,
        text_dict_keys=text_dict_keys,
        tokenization_batch_size=tokenization_batch_size,
        seed=seed,
        target_num_sequences=max_sequences,
        input_dirs=input_dirs,
        use_tqdm=use_tqdm,
    )

    if max_sequences is None:
        sequences = list(sequence_stream)
        return sequences, len(sequences) * max_length

    sequences, seen_train_tokens = reservoir_sample_sequences(
        sequence_stream,
        target_num_sequences=max_sequences,
        seed=seed,
        use_tqdm=use_tqdm,
    )
    return sequences, seen_train_tokens


def capped_sequence_allocation(
    unique: int,
    base_sequences: int,
    max_upsample_repeat_ratio: float,
) -> int:
    """Cap upsampling so repeats do not exceed ``unique * max_upsample_repeat_ratio``."""
    if unique <= 0:
        return 0
    max_repeat = int(unique * max_upsample_repeat_ratio)
    return min(base_sequences, unique + max_repeat)


def compute_balanced_sequence_allocations(
    unique_counts: dict[str, int],
    token_budget: int,
    max_length: int,
    max_upsample_repeat_ratio: float,
    raw_train_tokens: dict[str, int] | None = None,
) -> tuple[dict[str, int], dict]:
    """Assign per-n-gram sequence counts with capped upsampling and budget redistribution.

    Low-token n-grams are capped at ``unique + int(unique * max_upsample_repeat_ratio)``
    instead of being upsampled without limit. Any leftover budget is spread evenly across
    n-grams whose raw token stream can supply more than the base allocation without upsampling.
    """
    names = list(unique_counts.keys())
    if not names:
        return {}, {}

    raw_train_tokens = raw_train_tokens or {}
    total_target_sequences = token_budget // max_length
    base_sequences = total_target_sequences // len(names)
    allocations: dict[str, int] = {}
    high_token_names: list[str] = []

    def available_sequences(name: str) -> int:
        if name in raw_train_tokens and raw_train_tokens[name] > 0:
            return raw_train_tokens[name] // max_length
        return unique_counts[name]

    for name in names:
        unique = unique_counts[name]
        if unique <= 0:
            allocations[name] = 0
            continue
        if available_sequences(name) >= base_sequences:
            allocations[name] = base_sequences
            high_token_names.append(name)
        else:
            allocations[name] = capped_sequence_allocation(
                unique, base_sequences, max_upsample_repeat_ratio
            )

    assigned = sum(allocations.values())
    deficit = total_target_sequences - assigned
    meta = {
        "base_sequences_per_subfolder": base_sequences,
        "max_upsample_repeat_ratio": max_upsample_repeat_ratio,
        "initial_deficit_sequences": deficit,
        "high_token_subfolders": sorted(high_token_names),
    }

    if deficit > 0 and high_token_names:
        high_token_names = sorted(high_token_names)
        while deficit > 0:
            eligible = [
                name
                for name in high_token_names
                if available_sequences(name) > allocations[name]
            ]
            if not eligible:
                break
            extra_per = max(1, deficit // len(eligible))
            progress = False
            for name in eligible:
                if deficit <= 0:
                    break
                room = available_sequences(name) - allocations[name]
                extra = min(room, extra_per, deficit)
                if extra <= 0:
                    continue
                allocations[name] += extra
                deficit -= extra
                progress = True
            if not progress:
                break

    meta["final_deficit_sequences"] = total_target_sequences - sum(allocations.values())
    meta["redistributed_sequences"] = meta["initial_deficit_sequences"] - meta["final_deficit_sequences"]
    return allocations, meta


def sample_sequences_to_budget(
    sequences: list[np.ndarray],
    target_num_sequences: int,
    seed: int = 42,
) -> tuple[list[np.ndarray], dict]:
    """Upsample (with cycling) or downsample sequences to hit an exact sequence count.

    Returns:
        sampled sequences and stats dict with keys:
        unique_sequences, target_num_sequences, upsampled, upsample_repeats
    """
    stats = {
        "unique_sequences": len(sequences),
        "target_num_sequences": target_num_sequences,
        "upsampled": False,
        "upsample_repeats": 0,
        "budget_capped": False,
    }
    if target_num_sequences <= 0:
        return [], stats
    if not sequences:
        raise ValueError("Cannot sample sequences from an empty subfolder when a token budget is required.")

    rng = random.Random(seed)
    if len(sequences) >= target_num_sequences:
        indices = rng.sample(range(len(sequences)), target_num_sequences)
        return [sequences[i] for i in indices], stats

    stats["upsampled"] = True
    stats["upsample_repeats"] = target_num_sequences - len(sequences)
    shuffled = sequences.copy()
    rng.shuffle(shuffled)
    sampled: list[np.ndarray] = []
    while len(sampled) < target_num_sequences:
        for sequence in shuffled:
            sampled.append(sequence)
            if len(sampled) >= target_num_sequences:
                break
    return sampled, stats


def interleave_balanced_sequences(
    subfolder_sequences: dict[str, list[np.ndarray]],
    seed: int = 42,
) -> list[np.ndarray]:
    """Round-robin interleave sequences from each subfolder for balanced mixing."""
    rng = random.Random(seed)
    names = sorted(subfolder_sequences.keys())
    pools = {name: rng.sample(seqs, len(seqs)) for name, seqs in subfolder_sequences.items()}
    pointers = {name: 0 for name in names}
    total = sum(len(seqs) for seqs in subfolder_sequences.values())

    interleaved: list[np.ndarray] = []
    while len(interleaved) < total:
        progress = False
        for name in names:
            idx = pointers[name]
            if idx < len(pools[name]):
                interleaved.append(pools[name][idx])
                pointers[name] += 1
                progress = True
                if len(interleaved) >= total:
                    break
        if not progress:
            break
    return interleaved


def write_sequence_shards(
    sequences: list[np.ndarray],
    output_dir: str,
    shard_size: int = 1024,
    use_tqdm: bool = True,
) -> list[str]:
    os.makedirs(output_dir, exist_ok=True)
    shard_paths: list[str] = []
    shard_starts = range(0, len(sequences), shard_size)
    for shard_idx in tqdm(shard_starts, desc="Writing shards", unit="shard", disable=not use_tqdm):
        shard = np.stack(sequences[shard_idx : shard_idx + shard_size], axis=0)
        shard_path = os.path.join(output_dir, SHARD_FILENAME_TEMPLATE.format(shard_idx // shard_size))
        np.save(shard_path, shard, allow_pickle=False)
        shard_paths.append(shard_path)
    return shard_paths


def save_manifest(
    output_dir: str,
    *,
    max_length: int,
    tokenizer_path: str,
    text_key: str | list[str],
    total_sequences: int,
    total_train_tokens: int,
    balance_subfolders: bool,
    token_budget: int | None,
    subfolder_stats: dict[str, dict],
    shard_paths: list[str],
    input_dirs: list[str] | None = None,
    min_documents: int | None = None,
    discarded_subfolders: dict[str, int] | None = None,
    balance_config: dict | None = None,
) -> str:
    manifest = {
        "max_length": max_length,
        "sequence_length": max_length + 1,
        "tokenizer_path": tokenizer_path,
        "text_key": text_key,
        "total_sequences": total_sequences,
        "total_train_tokens": total_train_tokens,
        "balance_subfolders": balance_subfolders,
        "token_budget": token_budget,
        "balance_config": balance_config,
        "input_dirs": input_dirs,
        "min_documents": min_documents,
        "discarded_subfolders": discarded_subfolders or {},
        "subfolder_stats": subfolder_stats,
        "shards": [os.path.relpath(path, output_dir) for path in shard_paths],
    }
    manifest_path = os.path.join(output_dir, MANIFEST_FILENAME)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest_path


def load_manifest(tokenized_dir: str) -> dict:
    manifest_path = os.path.join(tokenized_dir, MANIFEST_FILENAME)
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Tokenized manifest not found: {manifest_path}")
    with open(manifest_path, encoding="utf-8") as f:
        return json.load(f)
