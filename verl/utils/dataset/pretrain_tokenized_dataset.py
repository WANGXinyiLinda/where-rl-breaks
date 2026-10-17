# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable
# License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Memory-mapped pretrain dataset loaded from offline tokenized shards."""

from __future__ import annotations

import os
import random

import numpy as np
import torch
from omegaconf import DictConfig
from torch.utils.data import Dataset

from verl.utils.model import compute_position_id_with_mask

from .pretrain_token_utils import load_manifest


class PretrainTokenizedDataset(Dataset):
    """Load packed pre-tokenized sequences from offline shards via mmap."""

    def __init__(
        self,
        parquet_files=None,
        tokenizer=None,
        config: DictConfig | dict | None = None,
        max_num_data: int | None = None,
    ):
        del parquet_files, tokenizer  # Unused; kept for create_sft_dataset compatibility.
        config = config or {}
        tokenized_dir = config.get("tokenized_dir")
        if not tokenized_dir:
            raise ValueError("PretrainTokenizedDataset requires data.tokenized_dir to be set.")

        self.tokenized_dir = tokenized_dir
        self.seed = config.get("seed", 42)
        self.max_num_data = max_num_data

        manifest = load_manifest(self.tokenized_dir)
        self.max_length = manifest["max_length"]
        self.sequence_length = manifest["sequence_length"]
        self._shard_paths = [os.path.join(self.tokenized_dir, rel_path) for rel_path in manifest["shards"]]
        if not self._shard_paths:
            raise ValueError(f"No tokenized shards listed in manifest under {self.tokenized_dir}")

        self._shards = [np.load(path, mmap_mode="r") for path in self._shard_paths]
        self._shard_lengths = [shard.shape[0] for shard in self._shards]
        self._num_sequences = sum(self._shard_lengths)
        self._global_indices = self._build_global_indices()

        if self.max_num_data is None:
            self.max_num_data = self._num_sequences
        elif self.max_num_data > self._num_sequences:
            repeats = (self.max_num_data + self._num_sequences - 1) // self._num_sequences
            self._global_indices = (self._global_indices * repeats)[: self.max_num_data]
        else:
            self._global_indices = self._global_indices[: self.max_num_data]

    def _build_global_indices(self) -> list[tuple[int, int]]:
        indices: list[tuple[int, int]] = []
        for shard_idx, shard_len in enumerate(self._shard_lengths):
            indices.extend((shard_idx, row_idx) for row_idx in range(shard_len))
        return indices

    def set_epoch(self, epoch: int):
        rng = random.Random(self.seed + epoch)
        rng.shuffle(self._global_indices)

    def __len__(self) -> int:
        return self.max_num_data

    def __getitem__(self, item: int):
        shard_idx, row_idx = self._global_indices[item]
        input_ids = torch.from_numpy(np.asarray(self._shards[shard_idx][row_idx], dtype=np.int64)).long()
        attention_mask = torch.ones_like(input_ids).bool()
        position_ids = compute_position_id_with_mask(attention_mask)
        loss_mask = attention_mask.clone()
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "loss_mask": loss_mask,
        }
