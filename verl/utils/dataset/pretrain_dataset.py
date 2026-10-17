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
"""
Pretrain dataset for next-token prediction
- Supports multiple shards (parquet files)
- Can load all parquet files from a directory automatically
- Loads data into memory for efficient training
- Each parquet file contains text data for pretraining
"""

import os
import glob
import pandas as pd
import numpy as np
from typing import Dict, List
import random
import torch
import torch.distributed as dist
from omegaconf.listconfig import ListConfig
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

from verl.utils import hf_tokenizer
from verl.utils.fs import copy_to_local
from verl.utils.model import compute_position_id_with_mask


class PretrainDataset(Dataset):
    """
    This is an in-memory PretrainDataset for next-token prediction

    Arguments:
        parquet_files: Can be:
            - A single parquet file path (string)
            - A directory path containing parquet files (string)
            - A list of parquet file paths
            - A list containing mix of file paths and directory paths
        tokenizer: HuggingFace tokenizer
        config: Data configuration
    """

    def __init__(self, parquet_files: str | ListConfig, tokenizer, config, max_num_data=None):
        text_key = config.get("text_key", "text")
        text_dict_keys = config.get("text_dict_keys", None)
        max_length = config.get("max_length", 1024)
        use_shm = config.get("use_shm", False)
        self.memory_config = config.get("memory_management", {})
        self.tokenization_batch_size = self.memory_config.get("tokenization_batch_size", 1000)
        self.max_num_data = max_num_data
        self.use_shm = use_shm
        self.seed = config.get("seed", 42)

        # Handle different input types for parquet_files
        if isinstance(parquet_files, str):
            # Check if it's a directory path
            if os.path.isdir(parquet_files):
                # Load all parquet files from directory
                parquet_files = self._find_parquet_files_in_directory(parquet_files)
            else:
                # Single file
                parquet_files = [parquet_files]
        elif isinstance(parquet_files, ListConfig):
            # Convert ListConfig to regular list and check for directories
            parquet_files = list(parquet_files)
            expanded_files = []
            for file_path in parquet_files:
                if os.path.isdir(file_path):
                    expanded_files.extend(self._find_parquet_files_in_directory(file_path))
                else:
                    expanded_files.append(file_path)
            parquet_files = expanded_files
        else:
            # Assume it's already a list
            parquet_files = list(parquet_files)

        self.parquet_files = parquet_files
        if isinstance(tokenizer, str):
            tokenizer = hf_tokenizer(tokenizer)
        self.tokenizer: PreTrainedTokenizer = tokenizer

        self.text_key = text_key if isinstance(text_key, tuple | list) else [text_key]
        self.text_dict_keys = text_dict_keys if text_dict_keys else []

        self.max_length = max_length
        
        random.seed(self.seed)

        self._download()
        self._read_files_and_tokenize()
    
    def set_epoch(self, epoch):
        self.seed += epoch
        # random shuffle the dataset (keep the same seed across all ranks)
        temp = list(zip(self.tokenized_input_ids, self.tokenized_attention_masks))
        random.shuffle(temp)
        self.tokenized_input_ids, self.tokenized_attention_masks = zip(*temp)
        
    def _find_parquet_files_in_directory(self, directory_path: str) -> list:
        """
        Find all parquet files in a directory (including subdirectories).
        
        Args:
            directory_path: Path to the directory containing parquet files
            
        Returns:
            List of parquet file paths
        """
        # Use glob to find all parquet files recursively
        pattern = os.path.join(directory_path, "**", "*.parquet")
        parquet_files = glob.glob(pattern, recursive=True)
        
        # Sort files for consistent ordering
        parquet_files.sort()
        
        if not parquet_files:
            raise ValueError(f"No parquet files found in directory: {directory_path}")
        
        print(f"Found {len(parquet_files)} parquet files in directory: {directory_path}")
        return parquet_files

    def _download(self):
        for i, parquet_file in enumerate(self.parquet_files):
            self.parquet_files[i] = copy_to_local(parquet_file, verbose=True, use_shm=self.use_shm)
            
    def group_texts(self, examples: Dict[str, List[np.ndarray]]) -> Dict[str, List[np.ndarray]]:
        # Concatenate all texts.
        concatenated_examples = {k: np.concatenate(v) for k, v in examples.items()}
        total_length = len(concatenated_examples[next(iter(examples.keys()))])
        # WARNING: We drop the small remainder, we could add padding if the model supported it instead of this drop, you can
        # customize this part to your needs.
        if total_length >= self.max_length + 1:
            total_length = ((total_length - 1) // self.max_length) * self.max_length + 1
        # Split by chunks of sequence_length.
        result = {
            k: [
                t[i : i + self.max_length + 1] for i in range(0, total_length - (self.max_length + 1), self.max_length)
            ]
            for k, t in concatenated_examples.items()
        }
        return result

    def _tokenize_and_group_texts(self, texts: List[str]) -> Dict[str, List[np.ndarray]]:
        # Add special tokens for pretraining
        processed_texts = []
        for text in texts:
            processed_text = text
            if hasattr(self.tokenizer, 'bos_token') and self.tokenizer.bos_token is not None:
                processed_text = self.tokenizer.bos_token + processed_text
            if hasattr(self.tokenizer, 'eos_token') and self.tokenizer.eos_token is not None:
                processed_text = processed_text + self.tokenizer.eos_token
            processed_texts.append(processed_text)
        
        # Process in batches to manage memory
        all_tokenized = {'input_ids': [], 'attention_mask': []}
        
        for i in range(0, len(processed_texts), self.tokenization_batch_size):
            batch_texts = processed_texts[i:i + self.tokenization_batch_size]
            
            tokenized_batch = self.tokenizer.batch_encode_plus(
                batch_texts, 
                return_attention_mask=True, 
                return_token_type_ids=False,
                add_special_tokens=False
            )
            
            # Convert to numpy arrays
            tokenized_batch = {k: [np.array(tokenized_texts) for tokenized_texts in v] for k, v in tokenized_batch.items()}
            
            # Group texts for this batch
            grouped_batch = self.group_texts(tokenized_batch)
            
            # Append to results
            for key in all_tokenized:
                all_tokenized[key].extend(grouped_batch[key])
                
        return all_tokenized

    def _read_files_and_tokenize(self):
        def series_to_item(ls):
            import numpy
            import pandas

            while isinstance(ls, pandas.core.series.Series | numpy.ndarray) and len(ls) == 1:
                ls = ls[0]
            return ls
        
        self.dataframe = []
        for parquet_file in self.parquet_files:
            # read parquet files and cache
            self.dataframe.append(pd.read_parquet(parquet_file))
        self.dataframe = pd.concat(self.dataframe)
        
        # random shuffle the dataset (keep the same seed across all ranks)
        self.dataframe = self.dataframe.sample(frac=1, random_state=self.seed)
        
        # Load text data for pretraining
        self.texts = self.dataframe[self.text_key]
        for key in self.text_dict_keys:
            # type(x): pandas.core.series.Series
            # type(x[0]): numpy.ndarray
            # type(x[0][0]): dict
            try:
                self.texts = self.texts.apply(lambda x: series_to_item(x)[key], axis=1)  # noqa: B023
            except Exception:
                print(f"self.texts={self.texts}")
                raise
        if isinstance(self.texts, pd.DataFrame):
            self.texts = self.texts.squeeze()
        self.texts = self.texts.tolist()
        
        # Tokenize and group texts using the packing method
        print(f"Tokenizing and grouping {len(self.texts)} texts...")
        tokenized_data = self._tokenize_and_group_texts(self.texts)
        
        # Store the tokenized data
        self.tokenized_input_ids = tokenized_data['input_ids']
        self.tokenized_attention_masks = tokenized_data.get('attention_mask', [])
        # Calculate total number of sequences after grouping
        num_sequences = len(self.tokenized_input_ids)
        if self.max_num_data is None:
            self.max_num_data = num_sequences
            
        print(f"Created {num_sequences} sequences from {len(self.texts)} texts")
        print(f"Kept {self.max_num_data} sequences")
        
        # uniform the length of each shard
        if self.max_num_data <= num_sequences:
            self.tokenized_input_ids = self.tokenized_input_ids[: self.max_num_data]
            self.tokenized_attention_masks = self.tokenized_attention_masks[: self.max_num_data]
        elif num_sequences == 0:
            raise ValueError("No tokenized sequences available for PretrainDataset.")
        else:
            repeats = (self.max_num_data + num_sequences - 1) // num_sequences
            self.tokenized_input_ids = (self.tokenized_input_ids * repeats)[: self.max_num_data]
            if self.tokenized_attention_masks:
                self.tokenized_attention_masks = (self.tokenized_attention_masks * repeats)[: self.max_num_data]

    def __len__(self):
        return self.max_num_data

    def __getitem__(self, item): # assume sequential sampling
        # Get the tokenized sequence
        input_ids = torch.from_numpy(self.tokenized_input_ids[item]).long()
        
        # Get attention mask if available, otherwise create one
        if self.tokenized_attention_masks and len(self.tokenized_attention_masks) > item:
            attention_mask = torch.from_numpy(self.tokenized_attention_masks[item]).bool()
        else:
            # Create attention mask (all tokens are valid since we're using packed sequences)
            attention_mask = torch.ones_like(input_ids).bool()
        # going to shift the input_ids by 1 in the trainer
        assert input_ids.shape[0] == self.max_length +  1
        assert attention_mask.shape[0] == self.max_length + 1

        position_ids = compute_position_id_with_mask(attention_mask)

        # For pretraining, we compute loss on all tokens (next-token prediction)
        # The loss mask is the same as attention mask
        loss_mask = attention_mask.clone()

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "loss_mask": loss_mask,
        }
