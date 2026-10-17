"""Helpers shared by mining/mine_patterns.py: rollout loading, reasoning-span extraction,
n-gram extraction and the stop-word filter. (Trimmed from the original cot_stats.py.)"""

import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import re

STOP_WORDS = {
    'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from', 'has', 'he',
    'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the', 'to', 'was', 'will', 'with',
    'the', 'be', 'to', 'of', 'and', 'a', 'in', 'that', 'have', 'i', 'it', 'for',
    'not', 'on', 'with', 'he', 'as', 'you', 'do', 'at', 'this', 'but', 'his', 'by',
    'from', 'they', 'we', 'say', 'her', 'she', 'or', 'an', 'will', 'my', 'one', 'all',
    'would', 'there', 'their', 'what', 'so', 'up', 'out', 'if', 'about', 'who', 'get',
    'which', 'go', 'me', 'when', 'make', 'can', 'like', 'time', 'no', 'just', 'him',
    'know', 'take', 'people', 'into', 'year', 'your', 'good', 'some', 'could', 'them',
    'see', 'other', 'than', 'then', 'now', 'look', 'only', 'come', 'its', 'over',
    'think', 'also', 'back', 'after', 'use', 'two', 'how', 'our', 'work', 'first',
    'well', 'way', 'even', 'new', 'want', 'because', 'any', 'these', 'give', 'day',
    'most', 'us', 'is', 'was', 'are', 'been', 'has', 'had', 'were', 'said', 'did',
    'having', 'may', 'should', 'am' 
}


def extract_spans(text: str, start_tag: str, end_tag: str) -> List[str]:
    """
    Extract all text spans between start and end tags.
    Handles multiple occurrences of the tags in the text.
    
    Args:
        text: Input text
        start_tag: Starting tag (e.g., '<think>')
        end_tag: Ending tag (e.g., '</think>')
        
    Returns:
        List of extracted text spans
    """
    spans = []
    try:
        current_pos = 0
        while True:
            start_idx = text.find(start_tag, current_pos)
            if start_idx == -1:
                start_idx = current_pos
            
            start_idx += len(start_tag)
            end_idx = text.find(end_tag, start_idx)
            
            span = text[start_idx:end_idx]
            if span:  # Only add non-empty spans
                spans.append(span)
            
            if end_idx == -1:
                break
            
            current_pos = end_idx + len(end_tag)
        
    except Exception:
        pass
    
    return spans


def load_validation_data(
    jsonl_paths: List[str] = None,
    validation_dir: Path = None, # path to validation data directory
    num_steps: int = None,
    k: int = 1,
    field: str = None,
    start_tag: str = None,
    end_tag: str = None
) -> List:
    """
    Load validation data from JSONL files.
    
    Can be called in two modes:
    1. With jsonl_paths: Load from specific file paths
    2. With validation_dir: Load from directory with step/k filtering
    
    Returns:
    - If field is None: List of full records (dictionaries)
    - If field is specified: List of extracted field values (strings)
    - If field + start_tag + end_tag: List of extracted spans from field
    
    Args:
        jsonl_paths: List of paths to JSONL files (mode 1)
        validation_dir: Path to validation data directory (mode 2)
        num_steps: Start from the num_steps-th step (mode 2, default: None = last step)
        k: Load k files from num_steps-th step (mode 2, default: 1)
        field: Field to extract from records (e.g., 'output'). If None, return full records.
        start_tag: Optional starting tag to extract span (e.g., '<think>')
        end_tag: Optional ending tag to extract span (e.g., '</think>')
        
    Returns:
        List of records (dicts) or extracted strings depending on parameters
    """
    # Determine which JSONL files to load
    if jsonl_paths is not None:
        # Mode 1: Use provided paths
        if isinstance(jsonl_paths, str):
            jsonl_paths = [jsonl_paths]
        files_to_load = jsonl_paths
    elif validation_dir is not None:
        # Mode 2: Load from directory with filtering
        assert k > 0, "k must be greater than 0"
        jsonl_files = sorted(Path(validation_dir).glob("*.jsonl"), key=lambda x: int(x.stem))
        idx = np.where(np.array([int(f.stem) for f in jsonl_files]) == num_steps)[0]
        if len(idx) == 0:
            raise ValueError(f"Step {num_steps} not found in validation directory {validation_dir}")
        start_index = idx[0] - k + 1
        files_to_load = [str(f) for f in jsonl_files[start_index: start_index + k]]
    else:
        raise ValueError("Either jsonl_paths or validation_dir must be provided")
    
    # Load data from files
    all_data = []
    skipped = 0
    outputs_with_multiple_spans = 0
    repeatives = ['to the beach', 'happy', 'go to the gym', 'go to the store', 'answer the question', 'will happen to the man?', 'Choose one of the', 'User:', 'a doctor']
    
    for jsonl_path in files_to_load:
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    if field is not None:
                        # Return list of extracted field values (strings)
                        if field in record:
                            output = record[field]
                            if isinstance(output, list):
                                output = output[0][0]
                            if start_tag and end_tag:
                                spans = extract_spans(output, start_tag, end_tag)
                                if len(spans) > 0:
                                    output = '/n'.join(spans)
                                    if len(spans) > 1:
                                        outputs_with_multiple_spans += 1
                            # remove any tag in the form of <...>
                            if '<answer>' in output:
                                output = output.split('<answer>')[0]
                            if '####' in output:
                                output = output.split('####')[0]
                            # count the number of repetitive phrases in the output
                            for phrase in repeatives:
                                num_phrase = output.count(phrase)
                                if num_phrase > 1:
                                    # remove anything after the second 'phrase'
                                    output = output.split(phrase)[0] + phrase + output.split(phrase)[1]
                                    print(f"  Warning: Found {num_phrase} '{phrase}' in the output, removed anything after the second '{phrase}'")
                            output = re.sub(r'<[^>]*>', '', output)
                            all_data.append(output)
                        else:
                            all_data.append(record.get(field, ""))
                    else:
                        # Return list of full records (dicts)
                        all_data.append(record)
    
    # Print warnings for span extraction
    if field and start_tag and end_tag:
        if skipped > 0:
            print(f"  Warning: Skipped {skipped} outputs where tags '{start_tag}' and '{end_tag}' were not found")
        if outputs_with_multiple_spans > 0:
            print(f"  Note: Found {outputs_with_multiple_spans} outputs with multiple tag occurrences")
    
    return all_data


def extract_ngrams(token_ids: List[int], n: int) -> List[Tuple[int, ...]]:
    """
    Extract n-grams from a list of token IDs.
    
    Args:
        token_ids: List of token IDs
        n: Size of n-grams
        
    Returns:
        List of n-grams (each is a tuple of token IDs)
    """
    ngrams = []
    for i in range(len(token_ids) - n + 1):
        ngram = tuple(token_ids[i:i+n])
        ngrams.append(ngram)
    return ngrams


def filter_ngrams(ngram_freq: Dict[str, int]) -> Dict[str, int]:
    """
    Filter out n-grams that contain only stop words or only non-alphabetical characters.
    
    Args:
        ngram_freq: Dictionary with n-gram frequencies
        
    Returns:
        Filtered dictionary with n-gram frequencies
    """
    filtered_freq = {
        ngram: freq 
        for ngram, freq in ngram_freq.items() 
        if any([any([c.isalpha() for c in gram]) for gram in ngram.split()]) and not any(c.isnumeric() for c in ngram)
    }
    return filtered_freq
