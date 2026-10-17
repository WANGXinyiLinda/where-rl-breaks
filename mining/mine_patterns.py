#!/usr/bin/env python3
"""
Script to mine high-frequency CoT patterns consisting of k n-grams that frequently co-occur.

This script uses frequent itemset mining to find sets of n-grams that often appear together
in the same Chain-of-Thought (CoT) response.

Usage:
    # Basic pattern mining with a range of n-gram sizes
    python mine_patterns.py --checkpoint_dir checkpoints/gsm8k/OLMo-2-0425-1B-Base_grpo_gsm8k \
        --step 210 --n_min 3 --n_max 6 --min_support 0.1 --max_pattern_size 3

    # With filtering and specific span extraction
    python mine_patterns.py --checkpoint_dir checkpoints/gsm8k/OLMo-2-0425-1B-Base_grpo_gsm8k \
        --step 210 --n_min 4 --n_max 8 --min_support 0.05 --max_pattern_size 5 \
        --filter_ngrams --start_tag '<think>' --end_tag '</think>'
    
    # Analyze patterns with validation accuracy
    python mine_patterns.py --checkpoint_dir checkpoints/gsm8k/OLMo-2-0425-1B-Base_grpo_gsm8k \
        --step 210 --n_min 3 --n_max 5 --min_support 0.1 --analyze_validation
    
    # With similar n-gram merging (reduces fragmentation from minor variations)
    python mine_patterns.py --checkpoint_dir checkpoints/gsm8k/OLMo-2-0425-1B-Base_grpo_gsm8k \
        --step 210 --n_min 4 --n_max 6 --min_support 0.05 \
        --merge_similar --similarity_threshold 0.85 --top_m_merge 1000
    
    # With semantic similarity merging (more aggressive, uses text embeddings)
    python mine_patterns.py --checkpoint_dir checkpoints/gsm8k/OLMo-2-0425-1B-Base_grpo_gsm8k \
        --step 210 --n_min 4 --n_max 6 --min_support 0.05 \
        --semantic_merge --semantic_threshold 0.8 --embedding_model all-MiniLM-L6-v2
    
    # With clustered semantic merging (uses agglomerative clustering)
    python mine_patterns.py --checkpoint_dir checkpoints/gsm8k/OLMo-2-0425-1B-Base_grpo_gsm8k \
        --step 210 --n_min 4 --n_max 6 --min_support 0.05 \
        --semantic_merge --semantic_threshold 0.75 --semantic_method clustered
    
    # With common span merging (further aggregates merge groups by common substring)
    python mine_patterns.py --checkpoint_dir checkpoints/gsm8k/OLMo-2-0425-1B-Base_grpo_gsm8k \
        --step 210 --n_min 4 --n_max 6 --min_support 0.05 \
        --semantic_merge --semantic_threshold 0.8 --common_span_merge
    
    # With masking: mask question-specific tokens before mining
    # This helps find generic reasoning patterns by removing question-specific content
    python mine_patterns.py --checkpoint_dir checkpoints/gsm8k/OLMo-2-0425-1B-Base_grpo_gsm8k \
        --step 210 --n_min 4 --n_max 6 --min_support 0.05 \
        --mask_question --question_field prompt
    
    # With masking: mask math expressions and code spans
    python mine_patterns.py --checkpoint_dir checkpoints/gsm8k/OLMo-2-0425-1B-Base_grpo_gsm8k \
        --step 210 --n_min 4 --n_max 6 --min_support 0.05 \
        --mask_math --mask_code
    
    # Combined masking: mask question tokens, math, and code
    python mine_patterns.py --checkpoint_dir checkpoints/gsm8k/OLMo-2-0425-1B-Base_grpo_gsm8k \
        --step 210 --n_min 4 --n_max 6 --min_support 0.05 \
        --mask_question --mask_math --mask_code --question_field prompt

    # Rollout-style JSONL (e.g. rollouts_mmlu_100.jsonl with dataset/input/rollouts per line)
    python mine_patterns.py --input_file checkpoints/general_reasoner/Qwen3-4B-Base/rollouts_mmlu_100.jsonl \
        --n_min 3 --n_max 6 --min_support 0.05 --max_pattern_size 3

    # With repetitive-pattern removal (collapses consecutive repeated phrases in rollout/CoT text)
    python mine_patterns.py --input_file checkpoints/general_reasoner/Qwen3-4B-Base/rollouts_gsm8k_100.jsonl \
        --n_min 3 --n_max 6 --min_support 0.05 --remove_repetitions --min_repeat_count 3
"""

import argparse
import json
import os
import re
import string
import difflib
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Dict, Tuple, Set, FrozenSet, Optional
from itertools import combinations

import numpy as np
from transformers import AutoTokenizer

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

# Import utilities from cot_stats.py
from cot_stats import (
    load_validation_data,
    extract_ngrams,
    extract_spans,
    filter_ngrams as filter_ngrams_dict,
    STOP_WORDS
)

# ==================== Data Source Detection ====================
# Patterns to infer data source from prompt when not logged (order matters: first match wins).
# Each entry: (pattern, source_name). Pattern is matched as prefix (startswith) against prompt.
DATA_SOURCE_PROMPT_PATTERNS = [
    ("Please answer the following multiple-choice questions step by step", "multiple_choice"),
    ("The user asks a context-dependent, multiple-choice question", "context_mc"),
    ("Answer the given question step by step and provide your reasoning process inside <think>", "open_qa"),
    ("Let's think step by step and output the final answer after", "gsm8k"),
]

# Repeat-phrase cleanup list (aligned with cot_stats; used when extracting CoT from a single record)
COT_REPEATIVES = [
    'to the beach', 'happy', 'go to the gym', 'go to the store', 'answer the question',
    'will happen to the man?', 'Choose one of the', 'User:', 'a doctor'
]


def remove_repetitive_patterns(
    text: str,
    min_repeats: int = 3,
    max_phrase_len: int = 200,
) -> str:
    """
    Detect and remove consecutive repetitive patterns in text.

    Finds substrings that repeat at least min_repeats times in a row (e.g. "X X X" or
    "終稿結束。終稿結束。終稿結束。") and collapses them to a single occurrence. This
    helps clean rollout/CoT text where the model has repeated a phrase or segment.

    Args:
        text: Input string (e.g. rollout text or CoT).
        min_repeats: Minimum number of consecutive repeats to collapse (e.g. 3 means
            "XX" is kept, "XXX" or more becomes "X"). Default 3.
        max_phrase_len: Maximum length of the repeating unit (characters). Prevents
            accidentally collapsing long valid repeated sentences. Default 200.

    Returns:
        Text with consecutive repetitive runs collapsed to one occurrence.
    """
    if not text or len(text) < 2:
        return text
    # Find shortest repeating unit that appears at least min_repeats times consecutively.
    # Regex: (.{1,max_phrase_len}?) is the unit, \1{min_repeats-1,} is (min_repeats-1) more
    # copies so we have min_repeats total and replace with single \1.
    pattern = re.compile(
        r"(.{1,%d}?)\1{%d,}" % (max_phrase_len, min_repeats - 1),
        re.DOTALL,
    )
    prev = None
    while prev != text:
        prev = text
        text = pattern.sub(r"\1", text)
    return text


def get_data_source_from_record(
    record: Dict,
    question_field: str = "prompt",
    prompt_field_candidates: Tuple[str, ...] = ("input", "prompt"),
) -> str:
    """
    Get data source for a rollout record. Uses logged 'data_source' if present,
    otherwise infers from the prompt (input) using known prompt prefixes.

    Args:
        record: Single rollout/validation record (dict).
        question_field: Field name used for question text (e.g. 'prompt' or 'input').
        prompt_field_candidates: Fields to check for prompt text when inferring (input often holds prompt in rollout data).

    Returns:
        Data source string (e.g. 'multiple_choice', 'open_qa', 'gsm8k'). 'unknown' if no match.
    """
    if not record:
        return "unknown"
    # Prefer explicit data_source if logged
    ds = record.get("data_source") or record.get("dataset") or record.get("source")
    if ds and isinstance(ds, str) and ds.strip():
        return ds.strip()
    # Infer from prompt: get prompt text from first available field
    prompt = None
    for key in prompt_field_candidates:
        if key in record and record[key]:
            val = record[key]
            if isinstance(val, str):
                prompt = val
                break
            if isinstance(val, list) and val and isinstance(val[0], (list, str)):
                prompt = val[0][0] if isinstance(val[0], list) else val[0]
                break
    if not prompt:
        prompt = record.get(question_field) or ""
    if not isinstance(prompt, str) or not prompt.strip():
        return "unknown"
    prompt = prompt.strip()
    for pattern, name in DATA_SOURCE_PROMPT_PATTERNS:
        if prompt.startswith(pattern):
            return name
    # Substring fallback for "####" (math-style)
    if "####" in prompt or "output the final answer after" in prompt.lower():
        return "gsm8k"
    return "unknown"


def extract_cot_from_record(
    record: Dict,
    cot_field: str = "output",
    start_tag: Optional[str] = "<think>",
    end_tag: Optional[str] = "</think>",
    remove_repetitions: bool = False,
    min_repeat_count: int = 3,
    max_repeat_phrase_len: int = 200,
) -> Optional[str]:
    """
    Extract CoT text from a single record using the same logic as load_validation_data
    (span extraction, answer/#### truncation, repeat cleanup, tag removal).

    When remove_repetitions is True, consecutive repetitive patterns (e.g. the same
    phrase repeated 3+ times in a row) are collapsed to a single occurrence before
    applying the fixed COT_REPEATIVES list.

    Returns None if the record has no valid CoT content.
    """
    if not record or cot_field not in record:
        return None
    output = record[cot_field]
    if isinstance(output, list):
        output = output[0][0] if output and isinstance(output[0], (list, tuple)) else (output[0] if output else "")
    if not output or not isinstance(output, str):
        return None
    if start_tag and end_tag:
        spans = extract_spans(output, start_tag, end_tag)
        if spans:
            output = "/n".join(spans)
        # else: no spans (e.g. rollout text without think tags); keep full output for cleaning/mining
    if "<answer>" in output:
        output = output.split("<answer>")[0]
    if "####" in output:
        output = output.split("####")[0]
    if remove_repetitions:
        output = remove_repetitive_patterns(
            output,
            min_repeats=min_repeat_count,
            max_phrase_len=max_repeat_phrase_len,
        )
    for phrase in COT_REPEATIVES:
        n = output.count(phrase)
        if n > 1:
            parts = output.split(phrase, 2)  # at most 3 parts: before first, between first and second, rest
            if len(parts) >= 3:
                # Keep content up to and including second occurrence (match cot_stats behavior)
                output = parts[0] + phrase + parts[1]
    output = re.sub(r"<[^>]*>", "", output)
    return output.strip() or None


def _normalize_whitespace(s: str) -> str:
    """Collapse whitespace to single spaces and strip, for text comparison."""
    if not s or not isinstance(s, str):
        return ""
    return re.sub(r"\s+", " ", s).strip()


def _output_repeats_input(
    question: str,
    output: str,
    min_question_len: int = 20,
    overlap_ratio: float = 0.3,
) -> bool:
    """
    Return True if the output appears to be largely a repetition of the input (question).
    Used to skip records where the model mostly echoed the prompt.
    """
    q = _normalize_whitespace(question)
    o = _normalize_whitespace(output)
    if not q or not o or len(q) < min_question_len:
        return False
    # Output contains the full question and question is a large fraction of output
    if q in o and len(q) / len(o) >= overlap_ratio:
        return True
    # Output starts with a long prefix of the question (e.g. first 80% of question)
    prefix_len = max(min_question_len, int(0.8 * len(q)))
    if o.startswith(q[:prefix_len]):
        return True
    return False


def _ngram_from_input(ngram_str: str, question_norm: str) -> bool:
    """True if ngram text is contained in the question or contains the question (input repetition)."""
    if not question_norm or not ngram_str:
        return False
    ng = _normalize_whitespace(ngram_str)
    if not ng:
        return False
    return (ng in question_norm) or (question_norm in ng)


def filter_ngrams_repeated_from_input(
    ngram_set: Set[Tuple[int, ...]],
    question: str,
    tokenizer,
) -> Set[Tuple[int, ...]]:
    """Remove n-grams whose decoded text is just input (question) repetition."""
    question_norm = _normalize_whitespace(question)
    if not question_norm:
        return ngram_set
    kept = set()
    for ngram in ngram_set:
        ng_str = ngram_to_string(ngram, tokenizer).strip()
        if not _ngram_from_input(ng_str, question_norm):
            kept.add(ngram)
    return kept


def _get_question_from_record(
    record: Dict,
    question_field: str = "prompt",
    input_question_key: str = "question",
) -> str:
    """Extract question text from a record (handles input as str or dict)."""
    val = record.get(question_field) or record.get("input")
    if isinstance(val, str):
        return val
    if isinstance(val, dict):
        return val.get(input_question_key, "") or ""
    return str(val) if val else ""


def _sanitize_data_source_for_path(name: str) -> str:
    """Sanitize data source string for use in file paths (alphanumeric and underscores)."""
    return re.sub(r"[^\w\-]+", "_", name).strip("_") or "unknown"


def _is_rollout_format_jsonl(jsonl_path: str) -> bool:
    """
    Peek at the first non-empty line of a JSONL file to detect rollout format.
    Rollout format: each line has 'rollouts' (list of {text, ...}) and 'input' (question),
    and typically no top-level 'output' field.
    """
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                return False
            if isinstance(record, dict) and "rollouts" in record and isinstance(record.get("rollouts"), list):
                return True
            return False
    return False


def load_rollout_jsonl(
    jsonl_paths: List[str],
    cot_field_in_rollout: str = "text",
    input_question_key: str = "question",
) -> List[Dict]:
    """
    Load rollout-style JSONL where each line has:
      - dataset: optional str (e.g. 'cais/mmlu')
      - input: dict with question text (e.g. input['question']) or str
      - rollouts: list of dicts, each with e.g. 'text' (model output) and optionally 'correct'

    Flattens to one record per rollout so downstream code (extract_cot_from_record,
    get_data_source_from_record) sees the same shape as load_validation_data:
      - output: rollout text (so cot_field='output' works)
      - input: question string (for data source inference)
      - dataset / data_source: from line if present
    """
    if isinstance(jsonl_paths, str):
        jsonl_paths = [jsonl_paths]
    all_records = []
    for path in jsonl_paths:
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    line_data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(line_data, dict) or "rollouts" not in line_data:
                    continue
                rollouts = line_data.get("rollouts") or []
                raw_input = line_data.get("input")
                if isinstance(raw_input, dict):
                    question = raw_input.get(input_question_key, "")
                elif isinstance(raw_input, str):
                    question = raw_input
                else:
                    question = str(raw_input) if raw_input is not None else ""
                dataset = line_data.get("dataset") or line_data.get("data_source") or ""
                for r in rollouts:
                    if not isinstance(r, dict):
                        continue
                    text = r.get(cot_field_in_rollout)
                    if text is None or not isinstance(text, str) or not text.strip():
                        continue
                    record = {
                        "output": text,
                        "input": question,
                        "prompt": question,
                    }
                    if dataset:
                        record["dataset"] = dataset
                        record["data_source"] = dataset
                    if "correct" in r:
                        record["correct"] = r["correct"]
                        # Accuracy logic uses score_field (default "score") and treats value > 0.9 as correct
                        record["score"] = 1.0 if r["correct"] else 0.0
                    all_records.append(record)
    return all_records


# ==================== Masking Constants and Functions ====================

# Default mask token (will be overridden by tokenizer's special token if available)
MASK_TOKEN = "<unk>"


def get_mask_token_str(tokenizer) -> str:
    """
    Get the mask token string from the tokenizer.
    
    Prefers unk_token, then pad_token, then a default.
    
    Args:
        tokenizer: The tokenizer
        
    Returns:
        String to use for text-level masking
    """
    # Prefer unk_token as it's commonly available
    if hasattr(tokenizer, 'unk_token') and tokenizer.unk_token is not None:
        return tokenizer.unk_token
    
    # Try pad_token
    if hasattr(tokenizer, 'pad_token') and tokenizer.pad_token is not None:
        return tokenizer.pad_token
    
    # Try mask_token (BERT-style)
    if hasattr(tokenizer, 'mask_token') and tokenizer.mask_token is not None:
        return tokenizer.mask_token
    
    # Fallback
    return MASK_TOKEN


def collapse_consecutive_masks(text: str, mask_token: str) -> str:
    """
    Collapse multiple consecutive mask tokens into a single one.
    
    Also handles mask tokens separated only by whitespace.
    
    Args:
        text: Text potentially containing consecutive mask tokens
        mask_token: The mask token string (e.g., '<unk>')
        
    Returns:
        Text with consecutive mask tokens collapsed
    """
    if not mask_token:
        return text
    
    # Escape special regex characters in mask token
    escaped_mask = re.escape(mask_token)
    
    # Pattern to match one or more mask tokens (possibly separated by whitespace)
    # This handles: <unk><unk>, <unk> <unk>, <unk>  <unk>, etc.
    pattern = rf'({escaped_mask}\s*)+'
    
    # Replace with single mask token
    result = re.sub(pattern, mask_token, text)
    
    return result


def get_mask_token_id(tokenizer, mask_token: str = None) -> int:
    """
    Get a suitable mask token ID from the tokenizer.
    
    Tries to find an existing mask/pad/unk token, or falls back to a common single-token.
    
    Args:
        tokenizer: The tokenizer
        mask_token: Optional custom mask token string
        
    Returns:
        Token ID to use for masking
    """
    # If custom mask token provided, try to use it
    if mask_token and mask_token.strip():
        ids = tokenizer.encode(mask_token, add_special_tokens=False)
        if len(ids) == 1:
            return ids[0]
    
    # Try to use tokenizer's built-in mask token
    if hasattr(tokenizer, 'mask_token_id') and tokenizer.mask_token_id is not None:
        return tokenizer.mask_token_id
    
    # Try pad token
    if hasattr(tokenizer, 'pad_token_id') and tokenizer.pad_token_id is not None:
        return tokenizer.pad_token_id
    
    # Try unk token
    if hasattr(tokenizer, 'unk_token_id') and tokenizer.unk_token_id is not None:
        return tokenizer.unk_token_id
    
    # Fallback: use a common single-character token (underscore is usually single token)
    fallback_tokens = ['_', '.', ',', ' ']
    for t in fallback_tokens:
        ids = tokenizer.encode(t, add_special_tokens=False)
        if len(ids) == 1:
            return ids[0]
    
    # Last resort: just use token ID 0
    return 0

# Regex patterns for detecting math expressions
MATH_PATTERNS = [
    # LaTeX math: $...$, $$...$$, \(...\), \[...\]
    r'\$\$[^\$]+\$\$',
    r'\$[^\$]+\$',
    r'\\\([^)]+\\\)',
    r'\\\[[^\]]+\\\]',
    # Equations with operators: expressions like "3 + 4 = 7", "x * y / z"
    r'\b\d+\s*[\+\-\*\/\^%]\s*\d+(?:\s*[\+\-\*\/\^%=<>]\s*\d+)*\b',
    # Numbers with units or in context: "100 dollars", "3.14", "1,000,000"
    r'\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b',  # Numbers with commas
    r'\b\d+\.\d+\b',  # Decimal numbers
    # Fractions: 1/2, 3/4
    r'\b\d+/\d+\b',
    # Percentages
    r'\b\d+(?:\.\d+)?%\b',
    # Scientific notation
    r'\b\d+(?:\.\d+)?[eE][+-]?\d+\b',
    # Variable assignments: x = 5, result = 100
    r'\b[a-zA-Z_]\w*\s*=\s*\d+(?:\.\d+)?\b',
    # Simple standalone numbers (integers)
    r'\b\d+\b',
]

# Regex patterns for detecting code spans
CODE_PATTERNS = [
    # Code blocks with triple backticks
    r'```[\s\S]*?```',
    # Inline code with single backticks
    r'`[^`]+`',
    # Common programming constructs
    r'\b(?:def|class|function|return|import|from|if|else|elif|for|while|try|except|with)\s+\w+',
    # Function calls: func(), method.call()
    r'\b\w+\s*\([^)]*\)',
    # Array/dict access: arr[0], dict["key"]
    r'\b\w+\s*\[[^\]]+\]',
    # Common operators in code: ==, !=, <=, >=, &&, ||, ++, --
    r'(?:==|!=|<=|>=|&&|\|\||\+\+|--)',
]


def get_question_tokens(
    question: str,
    tokenizer,
    include_subwords: bool = True
) -> Set[str]:
    """
    Extract non-stop word tokens from a question.
    
    Args:
        question: The question text
        tokenizer: Tokenizer for tokenizing the question
        include_subwords: If True, include subword tokens; if False, only full words
        
    Returns:
        Set of token strings (lowercased) that are not stop words
    """
    # Tokenize the question
    token_ids = tokenizer.encode(question, add_special_tokens=False)
    
    # Convert to strings and filter
    question_tokens = set()
    for tid in token_ids:
        token_str = tokenizer.decode([tid]).strip().lower()
        # Skip empty tokens, pure whitespace, and stop words
        if token_str and not token_str.isspace():
            # Check if token is a stop word (case-insensitive)
            if token_str not in STOP_WORDS:
                question_tokens.add(token_str)
                # Also add the original case version
                original_token = tokenizer.decode([tid]).strip()
                if original_token.lower() != original_token:
                    question_tokens.add(original_token.lower())
    
    return question_tokens


def mask_question_tokens_in_text(
    text: str,
    question_tokens: Set[str],
    tokenizer,
    mask_token: str = MASK_TOKEN,
    mask_token_id: int = None
) -> str:
    """
    Mask tokens in text that overlap with question tokens (non-stop words).
    
    Args:
        text: The CoT text to mask
        question_tokens: Set of token strings from the question (lowercase)
        tokenizer: Tokenizer for tokenizing the text
        mask_token: Token string to use for masking (used if mask_token_id not provided)
        mask_token_id: Token ID to use for masking (preferred over mask_token)
        
    Returns:
        Text with question-specific tokens masked
    """
    if not question_tokens:
        return text
    
    # Get mask token ID
    if mask_token_id is None:
        mask_token_id = get_mask_token_id(tokenizer, mask_token)
    
    # Tokenize the text
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    
    # Process each token
    masked_tokens = []
    for tid in token_ids:
        token_str = tokenizer.decode([tid]).strip().lower()
        # Check if this token overlaps with question tokens (and is not a stop word)
        if token_str in question_tokens and token_str not in STOP_WORDS:
            masked_tokens.append(mask_token_id)
        else:
            masked_tokens.append(tid)
    
    # Decode back to text
    return tokenizer.decode(masked_tokens, skip_special_tokens=False)


def mask_question_tokens_in_token_ids(
    token_ids: List[int],
    question_tokens: Set[str],
    tokenizer,
    mask_token_id: int = None
) -> List[int]:
    """
    Mask token IDs that overlap with question tokens (non-stop words).
    
    Args:
        token_ids: List of token IDs from the CoT
        question_tokens: Set of token strings from the question (lowercase)
        tokenizer: Tokenizer for decoding tokens
        mask_token_id: Token ID to use for masking (auto-detected if None)
        
    Returns:
        List of token IDs with question-specific tokens masked
    """
    if not question_tokens:
        return token_ids
    
    # Get mask token ID if not provided
    if mask_token_id is None:
        mask_token_id = get_mask_token_id(tokenizer)
    
    masked_ids = []
    for tid in token_ids:
        token_str = tokenizer.decode([tid]).strip().lower()
        # Check if this token overlaps with question tokens (and is not a stop word)
        if token_str in question_tokens and token_str not in STOP_WORDS:
            masked_ids.append(mask_token_id)
        else:
            masked_ids.append(tid)
    
    return masked_ids


def detect_math_spans(text: str) -> List[Tuple[int, int]]:
    """
    Detect math expression spans in text.
    
    Args:
        text: Input text
        
    Returns:
        List of (start, end) tuples for math spans
    """
    spans = []
    for pattern in MATH_PATTERNS:
        for match in re.finditer(pattern, text):
            spans.append((match.start(), match.end()))
    
    # Merge overlapping spans
    return _merge_overlapping_spans(spans)


def detect_code_spans(text: str) -> List[Tuple[int, int]]:
    """
    Detect code spans in text.
    
    Args:
        text: Input text
        
    Returns:
        List of (start, end) tuples for code spans
    """
    spans = []
    for pattern in CODE_PATTERNS:
        for match in re.finditer(pattern, text):
            spans.append((match.start(), match.end()))
    
    # Merge overlapping spans
    return _merge_overlapping_spans(spans)


def _merge_overlapping_spans(spans: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Merge overlapping spans into non-overlapping spans."""
    if not spans:
        return []
    
    # Sort by start position
    sorted_spans = sorted(spans, key=lambda x: x[0])
    
    merged = [sorted_spans[0]]
    for start, end in sorted_spans[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            # Overlapping, merge
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    
    return merged


def mask_spans_in_text(
    text: str,
    spans: List[Tuple[int, int]],
    mask_token: str = MASK_TOKEN
) -> str:
    """
    Mask specific spans in text with a mask token.
    
    Args:
        text: Input text
        spans: List of (start, end) tuples to mask
        mask_token: Token to use for masking
        
    Returns:
        Text with spans replaced by mask tokens
    """
    if not spans:
        return text
    
    # Sort spans by start position (descending) to replace from end to start
    sorted_spans = sorted(spans, key=lambda x: x[0], reverse=True)
    
    result = text
    for start, end in sorted_spans:
        result = result[:start] + mask_token + result[end:]
    
    return result


def mask_math_and_code_in_text(
    text: str,
    mask_math: bool = True,
    mask_code: bool = True,
    mask_token: str = MASK_TOKEN
) -> str:
    """
    Mask math expressions and code spans in text.
    
    Args:
        text: Input text
        mask_math: Whether to mask math expressions
        mask_code: Whether to mask code spans
        mask_token: Token to use for masking
        
    Returns:
        Text with math/code spans masked
    """
    all_spans = []
    
    if mask_math:
        math_spans = detect_math_spans(text)
        all_spans.extend(math_spans)
    
    if mask_code:
        code_spans = detect_code_spans(text)
        all_spans.extend(code_spans)
    
    # Merge all spans
    merged_spans = _merge_overlapping_spans(all_spans)
    
    return mask_spans_in_text(text, merged_spans, mask_token)


def mask_cot(
    cot_text: str,
    question: Optional[str] = None,
    tokenizer = None,
    mask_question_tokens: bool = False,
    mask_math: bool = False,
    mask_code: bool = False,
    mask_token: str = MASK_TOKEN,
    mask_token_id: int = None
) -> str:
    """
    Apply masking to a CoT text.
    
    This function can mask:
    1. Question-specific tokens (non-stop words that appear in both question and CoT)
    2. Math expressions
    3. Code spans
    
    After masking, consecutive mask tokens are collapsed into a single one.
    
    Args:
        cot_text: The Chain-of-Thought text to mask
        question: The question text (required if mask_question_tokens=True)
        tokenizer: Tokenizer (required if mask_question_tokens=True)
        mask_question_tokens: Whether to mask question-overlapping tokens
        mask_math: Whether to mask math expressions
        mask_code: Whether to mask code spans
        mask_token: Token string to use for text-level masking (math/code)
        mask_token_id: Token ID to use for token-level masking (question tokens)
        
    Returns:
        Masked CoT text
    """
    result = cot_text
    
    # First mask math and code (text-level replacement)
    if mask_math or mask_code:
        result = mask_math_and_code_in_text(result, mask_math, mask_code, mask_token)
    
    # Then mask question tokens (token-level replacement)
    if mask_question_tokens and question and tokenizer:
        question_tokens = get_question_tokens(question, tokenizer)
        result = mask_question_tokens_in_text(
            result, question_tokens, tokenizer, 
            mask_token=mask_token, mask_token_id=mask_token_id
        )
    
    # Collapse consecutive mask tokens into a single one
    if mask_token:
        result = collapse_consecutive_masks(result, mask_token)
    
    return result


def mask_cots_batch(
    cot_texts: List[str],
    questions: Optional[List[str]] = None,
    tokenizer = None,
    mask_question_tokens: bool = False,
    mask_math: bool = False,
    mask_code: bool = False,
    mask_token: str = MASK_TOKEN,
    verbose: bool = True
) -> List[str]:
    """
    Apply masking to a batch of CoT texts.
    
    Args:
        cot_texts: List of CoT texts to mask
        questions: List of corresponding questions (required if mask_question_tokens=True)
        tokenizer: Tokenizer (required if mask_question_tokens=True)
        mask_question_tokens: Whether to mask question-overlapping tokens
        mask_math: Whether to mask math expressions
        mask_code: Whether to mask code spans
        mask_token: Token string to use for text-level masking
        verbose: Whether to print progress
        
    Returns:
        List of masked CoT texts
    """
    if mask_question_tokens and (questions is None or len(questions) != len(cot_texts)):
        raise ValueError("questions must be provided and have same length as cot_texts when mask_question_tokens=True")
    
    if (mask_question_tokens or mask_math or mask_code) and tokenizer is None:
        raise ValueError("tokenizer must be provided when any masking is enabled")
    
    # Get consistent mask token from tokenizer
    mask_token_str = get_mask_token_str(tokenizer) if tokenizer else mask_token
    mask_token_id = get_mask_token_id(tokenizer, mask_token_str) if tokenizer else None
    
    if verbose and tokenizer:
        print(f"  Using mask token: '{mask_token_str}' (ID: {mask_token_id})")
    
    masked_cots = []
    total_chars_original = 0
    total_chars_masked = 0
    
    for i, cot in enumerate(cot_texts):
        question = questions[i] if questions else None
        original_len = len(cot)
        masked = mask_cot(
            cot,
            question=question,
            tokenizer=tokenizer,
            mask_question_tokens=mask_question_tokens,
            mask_math=mask_math,
            mask_code=mask_code,
            mask_token=mask_token_str,  # Use consistent mask token string
            mask_token_id=mask_token_id
        )
        masked_cots.append(masked)
        total_chars_original += original_len
        total_chars_masked += len(masked)
    
    if verbose:
        # Count CoTs that were modified (different from original)
        modified_count = sum(1 for orig, masked in zip(cot_texts, masked_cots) if orig != masked)
        print(f"  Modified {modified_count}/{len(cot_texts)} CoTs")
        if total_chars_original > 0:
            reduction = (total_chars_original - total_chars_masked) / total_chars_original * 100
            print(f"  Character reduction: {reduction:.1f}%")
    
    return masked_cots


def tokenize_outputs(outputs: List[str], tokenizer_name: str = "meta-llama/Llama-2-7b-hf"):
    """
    Tokenize all outputs using the specified tokenizer.
    
    Args:
        outputs: List of output strings
        tokenizer_name: Name of the Hugging Face tokenizer
        
    Returns:
        Tuple of (tokenized_outputs, tokenizer)
    """
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    tokenized_outputs = []
    for output in outputs:
        tokens = tokenizer.encode(output, add_special_tokens=False)
        tokenized_outputs.append(tokens)
    return tokenized_outputs, tokenizer


def ngram_to_string(ngram: Tuple[int, ...], tokenizer) -> str:
    """Convert a token n-gram tuple to a string."""
    text = tokenizer.decode(ngram, skip_special_tokens=False)
    text = text.strip()
    return text


def filter_ngram(ngram_str: str) -> bool:
    """
    Check if an n-gram should be kept (returns True) or filtered out (returns False).
    Filters out n-grams that:
    - Contain only non-alphabetical characters
    - Contain numbers
    - Contain non-English (non-ASCII) letters
    - Have too high a ratio of punctuation/space to total length
    """
    # Must have at least one alphabetic character in some word
    words = ngram_str.split()
    has_alpha = any(any(c.isalpha() for c in word) for word in words)
    # Should not contain numbers
    has_number = any(c.isnumeric() for c in ngram_str)
    # Should not contain (...), [...], {...}
    has_parentheses = any(c in ['(', ')', '[', ']', '{', '}', '<', '>'] for c in ngram_str)
    # Reject if any character is a non-ASCII letter (non-English)
    has_non_english = any(c.isalpha() and ord(c) >= 128 for c in ngram_str)
    # Reject if too many characters are punctuation or space (e.g. " . . . " or "  ,  ,  ")
    if ngram_str:
        punct_or_space = sum(1 for c in ngram_str if c.isspace() or c in string.punctuation)
        ratio_punct_space = punct_or_space / len(ngram_str)
        too_much_punct_or_space = ratio_punct_space > 0.5
    else:
        too_much_punct_or_space = True
    return (
        has_alpha
        and not has_number
        and not has_parentheses
        and not has_non_english
        and not too_much_punct_or_space
    )


def extract_ngram_set_single(token_ids: List[int], n: int, tokenizer=None, 
                             filter_ngrams: bool = False, 
                             min_freq_per_doc: int = 1) -> Set[Tuple[int, ...]]:
    """
    Extract unique n-grams of a single size from a document (CoT).
    
    Args:
        token_ids: List of token IDs
        n: Size of n-grams
        tokenizer: Tokenizer for filtering (optional)
        filter_ngrams: Whether to filter out stop-word-only and non-alpha n-grams
        min_freq_per_doc: Minimum frequency within document to include n-gram
        
    Returns:
        Set of n-grams (each is a tuple of token IDs)
    """
    ngrams = extract_ngrams(token_ids, n)
    
    if min_freq_per_doc > 1:
        # Count occurrences within this document
        ngram_counts = Counter(ngrams)
        ngrams = [ng for ng, count in ngram_counts.items() if count >= min_freq_per_doc]
    
    ngram_set = set(ngrams)
    
    # Apply filtering if requested
    if filter_ngrams and tokenizer is not None:
        filtered_set = set()
        for ngram in ngram_set:
            ngram_str = ngram_to_string(ngram, tokenizer)
            ngram_str = ngram_str.strip()
            if filter_ngram(ngram_str):
                filtered_set.add(ngram)
        ngram_set = filtered_set
    
    return ngram_set


def extract_ngram_set(token_ids: List[int], n_min: int, n_max: int, 
                      tokenizer=None, filter_ngrams: bool = False, 
                      min_freq_per_doc: int = 1) -> Set[Tuple[int, ...]]:
    """
    Extract unique n-grams from a single document (CoT) for a range of n values.
    
    Args:
        token_ids: List of token IDs
        n_min: Minimum size of n-grams (inclusive)
        n_max: Maximum size of n-grams (inclusive)
        tokenizer: Tokenizer for filtering (optional)
        filter_ngrams: Whether to filter out stop-word-only and non-alpha n-grams
        min_freq_per_doc: Minimum frequency within document to include n-gram
        
    Returns:
        Set of n-grams of various sizes (each is a tuple of token IDs)
    """
    all_ngrams = set()
    
    for n in range(n_min, n_max + 1):
        ngram_set = extract_ngram_set_single(
            token_ids, n, tokenizer, filter_ngrams, min_freq_per_doc
        )
        all_ngrams.update(ngram_set)
    
    return all_ngrams


# ==================== Merge Similar N-grams Functions ====================

def merge_similar_ngrams(
    ngram_freq: Dict[Tuple[int, ...], int],
    tokenizer,
    similarity_threshold: float = 0.85,
    top_m: int = None,
    verbose: bool = True
) -> Tuple[Dict[Tuple[int, ...], Tuple[int, ...]], Dict[Tuple[int, ...], Dict]]:
    """
    Merge similar n-grams based on string similarity.
    
    Args:
        ngram_freq: Dictionary mapping n-gram tuples to their frequencies
        tokenizer: Tokenizer for converting n-grams to strings
        similarity_threshold: Minimum similarity ratio (0-1) to consider n-grams as similar
        top_m: If specified, only merge the top m most frequent n-grams
        verbose: Whether to print progress
        
    Returns:
        Tuple of:
        - ngram_to_representative: Dict mapping each n-gram to its representative
        - merge_groups: Dict mapping representative to merge info
    """
    if not ngram_freq:
        return {}, {}
    
    # Sort n-grams by frequency (descending) for consistent representative selection
    sorted_ngrams = sorted(ngram_freq.items(), key=lambda x: x[1], reverse=True)
    
    # Keep only top m if specified
    if top_m is not None and top_m > 0:
        sorted_ngrams = sorted_ngrams[:top_m]
        if verbose:
            print(f"  Keeping only top {top_m} n-grams for merging")
    
    # Convert n-grams to strings for similarity comparison
    ngram_strings = {ng: ngram_to_string(ng, tokenizer) for ng, _ in sorted_ngrams}
    
    # Track which n-grams have been merged
    ngram_to_representative = {}  # Maps each n-gram to its representative
    merge_groups = {}  # Maps representative to list of (ngram, freq) tuples
    
    for ngram, freq in sorted_ngrams:
        if ngram in ngram_to_representative:
            continue  # Already merged
        
        # This n-gram becomes a representative
        ngram_to_representative[ngram] = ngram
        merge_groups[ngram] = {
            'representative_string': ngram_strings[ngram],
            'merged_frequency': freq,
            'variants': [(ngram, freq)]
        }
        
        # Find similar n-grams that haven't been merged yet
        ngram_str = ngram_strings[ngram]
        for other_ngram, other_freq in sorted_ngrams:
            if other_ngram in ngram_to_representative:
                continue
            
            other_str = ngram_strings[other_ngram]
            
            # Only compare n-grams of similar length (within 2 tokens)
            if abs(len(ngram) - len(other_ngram)) > 2:
                continue
            
            # Calculate similarity
            similarity = difflib.SequenceMatcher(None, ngram_str, other_str).ratio()
            
            if similarity >= similarity_threshold:
                ngram_to_representative[other_ngram] = ngram
                merge_groups[ngram]['variants'].append((other_ngram, other_freq))
                merge_groups[ngram]['merged_frequency'] += other_freq
    
    # Sort variants by frequency
    for rep in merge_groups:
        merge_groups[rep]['variants'] = sorted(
            merge_groups[rep]['variants'], 
            key=lambda x: x[1], 
            reverse=True
        )
    
    if verbose:
        original_count = len(sorted_ngrams)
        merged_count = len(merge_groups)
        print(f"  Merged {original_count} n-grams into {merged_count} representative groups")
        
        # Show some example merges
        multi_variant_groups = [
            (rep, info) for rep, info in merge_groups.items() 
            if len(info['variants']) > 1
        ]
        if multi_variant_groups:
            print(f"  Groups with multiple variants: {len(multi_variant_groups)}")
            # Show top 3 examples
            for rep, info in sorted(multi_variant_groups, 
                                   key=lambda x: len(x[1]['variants']), 
                                   reverse=True)[:3]:
                rep_str = info['representative_string']
                n_variants = len(info['variants'])
                print(f"    {repr(rep_str)}: {n_variants} variants")
    
    return ngram_to_representative, merge_groups


# ==================== Semantic Merge Functions ====================

def compute_cosine_similarity(embeddings: np.ndarray) -> np.ndarray:
    """
    Compute pairwise cosine similarity matrix for embeddings.
    
    Args:
        embeddings: 2D array of shape (n_samples, embedding_dim)
        
    Returns:
        Similarity matrix of shape (n_samples, n_samples)
    """
    # Normalize embeddings
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)  # Avoid division by zero
    normalized = embeddings / norms
    
    # Compute cosine similarity
    similarity = np.dot(normalized, normalized.T)
    return similarity


def merge_similar_ngrams_semantic(
    ngram_freq: Dict[Tuple[int, ...], int],
    tokenizer,
    embedding_model: str = "all-MiniLM-L6-v2",
    similarity_threshold: float = 0.8,
    top_m: int = None,
    batch_size: int = 256,
    verbose: bool = True
) -> Tuple[Dict[Tuple[int, ...], Tuple[int, ...]], Dict[Tuple[int, ...], Dict]]:
    """
    Merge similar n-grams based on semantic similarity using text embeddings.
    
    This is more aggressive than string-based similarity as it can merge
    n-grams that have similar meaning but different surface forms.
    
    Args:
        ngram_freq: Dictionary mapping n-gram tuples to their frequencies
        tokenizer: Tokenizer for converting n-grams to strings
        embedding_model: Name of the sentence-transformers model to use
        similarity_threshold: Minimum cosine similarity (0-1) to consider n-grams as similar
        top_m: If specified, only merge the top m most frequent n-grams
        batch_size: Batch size for embedding computation
        verbose: Whether to print progress
        
    Returns:
        Tuple of:
        - ngram_to_representative: Dict mapping each n-gram to its representative
        - merge_groups: Dict mapping representative to merge info
    """
    if not SENTENCE_TRANSFORMERS_AVAILABLE:
        raise ImportError(
            "sentence-transformers is required for semantic merging. "
            "Install it with: pip install sentence-transformers"
        )
    
    if not ngram_freq:
        return {}, {}
    
    if verbose:
        print(f"  Loading embedding model: {embedding_model}")
    
    # Load the embedding model
    model = SentenceTransformer(embedding_model)
    
    # Sort n-grams by frequency (descending) for consistent representative selection
    sorted_ngrams = sorted(ngram_freq.items(), key=lambda x: x[1], reverse=True)
    
    # Keep only top m if specified
    if top_m is not None and top_m > 0:
        sorted_ngrams = sorted_ngrams[:top_m]
        if verbose:
            print(f"  Keeping only top {top_m} n-grams for semantic merging")
    
    # Convert n-grams to strings
    ngrams_list = [ng for ng, _ in sorted_ngrams]
    ngram_strings = [ngram_to_string(ng, tokenizer) for ng in ngrams_list]
    
    if verbose:
        print(f"  Computing embeddings for {len(ngram_strings)} n-grams...")
    
    # Compute embeddings in batches
    embeddings = model.encode(
        ngram_strings, 
        batch_size=batch_size, 
        show_progress_bar=verbose,
        convert_to_numpy=True
    )
    
    if verbose:
        print(f"  Computing pairwise cosine similarities...")
    
    # Compute cosine similarity matrix
    similarity_matrix = compute_cosine_similarity(embeddings)
    
    # Greedy clustering: assign each n-gram to the most similar representative
    # that is above the threshold. Process in frequency order.
    ngram_to_representative = {}
    merge_groups = {}
    
    # Map from index to ngram for easier lookup
    idx_to_ngram = {i: ng for i, ng in enumerate(ngrams_list)}
    ngram_to_idx = {ng: i for i, ng in enumerate(ngrams_list)}
    
    # Track which indices have been assigned
    assigned = set()
    
    for i, (ngram, freq) in enumerate(sorted_ngrams):
        if i in assigned:
            continue
        
        # This n-gram becomes a representative
        ngram_to_representative[ngram] = ngram
        merge_groups[ngram] = {
            'representative_string': ngram_strings[i],
            'merged_frequency': freq,
            'variants': [(ngram, freq)],
            'variant_similarities': [1.0]  # Self-similarity
        }
        assigned.add(i)
        
        # Find all similar n-grams that haven't been assigned yet
        for j in range(i + 1, len(sorted_ngrams)):
            if j in assigned:
                continue
            
            similarity = similarity_matrix[i, j]
            
            if similarity >= similarity_threshold:
                other_ngram = idx_to_ngram[j]
                other_freq = sorted_ngrams[j][1]
                
                ngram_to_representative[other_ngram] = ngram
                merge_groups[ngram]['variants'].append((other_ngram, other_freq))
                merge_groups[ngram]['variant_similarities'].append(float(similarity))
                merge_groups[ngram]['merged_frequency'] += other_freq
                assigned.add(j)
    
    # Sort variants by frequency
    for rep in merge_groups:
        # Sort variants and similarities together by frequency
        combined = list(zip(
            merge_groups[rep]['variants'], 
            merge_groups[rep]['variant_similarities']
        ))
        combined.sort(key=lambda x: x[0][1], reverse=True)
        merge_groups[rep]['variants'] = [v for v, _ in combined]
        merge_groups[rep]['variant_similarities'] = [s for _, s in combined]
    
    if verbose:
        original_count = len(sorted_ngrams)
        merged_count = len(merge_groups)
        print(f"  Merged {original_count} n-grams into {merged_count} representative groups (semantic)")
        
        # Show some example merges
        multi_variant_groups = [
            (rep, info) for rep, info in merge_groups.items() 
            if len(info['variants']) > 1
        ]
        if multi_variant_groups:
            print(f"  Groups with multiple variants: {len(multi_variant_groups)}")
            # Show top 5 examples with highest number of variants
            sorted_groups = sorted(
                multi_variant_groups, 
                key=lambda x: len(x[1]['variants']), 
                reverse=True
            )
            for rep, info in sorted_groups[:5]:
                rep_str = info['representative_string']
                n_variants = len(info['variants'])
                # Show some variant examples
                variant_examples = [
                    ngram_to_string(ng, tokenizer) 
                    for ng, _ in info['variants'][1:4]  # Skip first (it's the rep)
                ]
                print(f"    {repr(rep_str)}: {n_variants} variants")
                for ex, sim in zip(variant_examples, info['variant_similarities'][1:4]):
                    print(f"      - {repr(ex)} (sim={sim:.3f})")
    
    return ngram_to_representative, merge_groups


def merge_similar_ngrams_semantic_clustered(
    ngram_freq: Dict[Tuple[int, ...], int],
    tokenizer,
    embedding_model: str = "all-MiniLM-L6-v2",
    similarity_threshold: float = 0.8,
    top_m: int = None,
    batch_size: int = 256,
    verbose: bool = True
) -> Tuple[Dict[Tuple[int, ...], Tuple[int, ...]], Dict[Tuple[int, ...], Dict]]:
    """
    Merge similar n-grams using agglomerative clustering on embeddings.
    
    This approach uses hierarchical clustering to find groups of semantically
    similar n-grams, which can be more principled than greedy assignment.
    
    Args:
        ngram_freq: Dictionary mapping n-gram tuples to their frequencies
        tokenizer: Tokenizer for converting n-grams to strings
        embedding_model: Name of the sentence-transformers model to use
        similarity_threshold: Minimum cosine similarity (0-1) for clustering
        top_m: If specified, only merge the top m most frequent n-grams
        batch_size: Batch size for embedding computation
        verbose: Whether to print progress
        
    Returns:
        Tuple of:
        - ngram_to_representative: Dict mapping each n-gram to its representative
        - merge_groups: Dict mapping representative to merge info
    """
    if not SENTENCE_TRANSFORMERS_AVAILABLE:
        raise ImportError(
            "sentence-transformers is required for semantic merging. "
            "Install it with: pip install sentence-transformers"
        )
    
    try:
        from sklearn.cluster import AgglomerativeClustering
    except ImportError:
        raise ImportError(
            "scikit-learn is required for clustered semantic merging. "
            "Install it with: pip install scikit-learn"
        )
    
    if not ngram_freq:
        return {}, {}
    
    if verbose:
        print(f"  Loading embedding model: {embedding_model}")
    
    # Load the embedding model
    model = SentenceTransformer(embedding_model)
    
    # Sort n-grams by frequency (descending)
    sorted_ngrams = sorted(ngram_freq.items(), key=lambda x: x[1], reverse=True)
    
    # Keep only top m if specified
    if top_m is not None and top_m > 0:
        sorted_ngrams = sorted_ngrams[:top_m]
        if verbose:
            print(f"  Keeping only top {top_m} n-grams for semantic merging")
    
    # Convert n-grams to strings
    ngrams_list = [ng for ng, _ in sorted_ngrams]
    freqs_list = [freq for _, freq in sorted_ngrams]
    ngram_strings = [ngram_to_string(ng, tokenizer) for ng in ngrams_list]
    
    if verbose:
        print(f"  Computing embeddings for {len(ngram_strings)} n-grams...")
    
    # Compute embeddings
    embeddings = model.encode(
        ngram_strings, 
        batch_size=batch_size, 
        show_progress_bar=verbose,
        convert_to_numpy=True
    )
    
    if verbose:
        print(f"  Running agglomerative clustering...")
    
    # Convert similarity threshold to distance threshold
    # cosine_distance = 1 - cosine_similarity
    distance_threshold = 1.0 - similarity_threshold
    
    # Run agglomerative clustering
    clustering = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=distance_threshold,
        metric='cosine',
        linkage='average'
    )
    cluster_labels = clustering.fit_predict(embeddings)
    
    n_clusters = len(set(cluster_labels))
    if verbose:
        print(f"  Found {n_clusters} clusters")
    
    # Group n-grams by cluster
    cluster_to_ngrams = defaultdict(list)
    for i, label in enumerate(cluster_labels):
        cluster_to_ngrams[label].append((ngrams_list[i], freqs_list[i], ngram_strings[i]))
    
    # For each cluster, select the most frequent n-gram as representative
    ngram_to_representative = {}
    merge_groups = {}
    
    for cluster_id, members in cluster_to_ngrams.items():
        # Sort by frequency (descending)
        members.sort(key=lambda x: x[1], reverse=True)
        
        # Most frequent becomes representative
        rep_ngram, rep_freq, rep_str = members[0]
        
        ngram_to_representative[rep_ngram] = rep_ngram
        merge_groups[rep_ngram] = {
            'representative_string': rep_str,
            'merged_frequency': sum(freq for _, freq, _ in members),
            'variants': [(ng, freq) for ng, freq, _ in members],
            'cluster_id': cluster_id
        }
        
        # Map all other members to representative
        for ng, freq, _ in members[1:]:
            ngram_to_representative[ng] = rep_ngram
    
    if verbose:
        original_count = len(sorted_ngrams)
        merged_count = len(merge_groups)
        print(f"  Merged {original_count} n-grams into {merged_count} clusters (semantic-clustered)")
        
        # Show some example merges
        multi_variant_groups = [
            (rep, info) for rep, info in merge_groups.items() 
            if len(info['variants']) > 1
        ]
        if multi_variant_groups:
            print(f"  Groups with multiple variants: {len(multi_variant_groups)}")
            sorted_groups = sorted(
                multi_variant_groups, 
                key=lambda x: len(x[1]['variants']), 
                reverse=True
            )
            for rep, info in sorted_groups[:5]:
                rep_str = info['representative_string']
                n_variants = len(info['variants'])
                variant_examples = [
                    ngram_to_string(ng, tokenizer) 
                    for ng, _ in info['variants'][1:4]
                ]
                print(f"    {repr(rep_str)}: {n_variants} variants")
                for ex in variant_examples:
                    print(f"      - {repr(ex)}")
    
    return ngram_to_representative, merge_groups


# ==================== Common Span Merge Functions ====================

def merge_ngrams_by_common_span(merged_data: Dict[Tuple[int, ...], Dict], tokenizer) -> Dict[str, Dict]:
    """
    Merge ngram groups by their largest common span.
    
    Args:
        merged_data: Dictionary from merge_similar_ngrams or merge_similar_ngrams_semantic with format:
            {ngram_tuple: {'merged_frequency': int, 'variants': [(ngram, freq), ...]}}
        tokenizer: Tokenizer for converting n-grams to strings
    
    Returns:
        Dictionary mapping common span to merged info including:
        - all original groups that share this common span
        - total frequency
        - all variants
    
    Also merges entries where one common_span_key is a substring of another.
    """
    merged = {}
    
    # First pass: group by common span
    for group_key, group_info in merged_data.items():
        # Convert n-gram tuples to strings for variant processing
        variants = []
        for v in group_info["variants"]:
            if isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], tuple):
                # Format: (ngram_tuple, freq)
                variants.append(ngram_to_string(v[0], tokenizer))
            elif isinstance(v, dict) and "ngram" in v:
                variants.append(v["ngram"])
            else:
                variants.append(str(v))
        
        # Find largest common span among all variants
        common_span = longest_common_substring(variants)
        
        # Clean up whitespace for the key but keep original for matching
        common_span_key = common_span.strip() if common_span.strip() else common_span
        
        if not common_span_key:
            # If no common span found, use the representative string
            common_span_key = group_info.get('representative_string', ngram_to_string(group_key, tokenizer))
            common_span_key = common_span_key.strip() if common_span_key.strip() else common_span_key
        
        if common_span_key not in merged:
            merged[common_span_key] = {
                "common_span": common_span_key,
                "total_frequency": 0,
                "original_groups": [],
                "all_variants": []
            }
        
        merged[common_span_key]["total_frequency"] += group_info["merged_frequency"]
        merged[common_span_key]["original_groups"].append(ngram_to_string(group_key, tokenizer))
        
        # Handle both tuple format and dict format for variants
        for v in group_info["variants"]:
            if isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], tuple):
                # Format: (ngram_tuple, freq)
                merged[common_span_key]["all_variants"].append({
                    "ngram": ngram_to_string(v[0], tokenizer), 
                    "frequency": v[1]
                })
            elif isinstance(v, dict):
                merged[common_span_key]["all_variants"].append(v)
            else:
                merged[common_span_key]["all_variants"].append({"ngram": str(v), "frequency": 0})
    
    # Second pass: merge entries where one key is a substring of another
    merged = _merge_substring_keys(merged)
    
    return merged


def _merge_substring_keys(merged: Dict[str, Dict]) -> Dict[str, Dict]:
    """
    Merge entries where one common_span_key is a substring of another.
    The shorter string becomes the canonical key.
    """
    keys = list(merged.keys())
    
    # Build a mapping from each key to its canonical (shortest containing) key
    # Use Union-Find like approach
    canonical = {k: k for k in keys}
    
    # Find all substring relationships
    for i, key1 in enumerate(keys):
        for j, key2 in enumerate(keys):
            if i >= j:
                continue
            
            # Check if one is substring of another
            if key1 in key2:
                # key1 is shorter, should be canonical
                shorter, longer = key1, key2
            elif key2 in key1:
                # key2 is shorter, should be canonical
                shorter, longer = key2, key1
            else:
                continue
            
            # Update canonical mappings - find roots first
            root_shorter = _find_root(canonical, shorter)
            root_longer = _find_root(canonical, longer)
            
            # Merge to the shorter root
            if len(root_shorter) <= len(root_longer):
                canonical[root_longer] = root_shorter
            else:
                canonical[root_shorter] = root_longer
    
    # Flatten all canonical mappings to their final roots
    for key in keys:
        canonical[key] = _find_root(canonical, key)
    
    # Build the final merged dict
    final_merged = {}
    for key in keys:
        root = canonical[key]
        
        if root not in final_merged:
            final_merged[root] = {
                "common_span": root,
                "total_frequency": 0,
                "original_groups": [],
                "all_variants": []
            }
        
        # Merge data from this key into the root
        final_merged[root]["total_frequency"] += merged[key]["total_frequency"]
        final_merged[root]["original_groups"].extend(merged[key]["original_groups"])
        final_merged[root]["all_variants"].extend(merged[key]["all_variants"])
    
    return final_merged


def _find_root(canonical: Dict[str, str], key: str) -> str:
    """Find the root canonical key using path compression."""
    if canonical[key] != key:
        canonical[key] = _find_root(canonical, canonical[key])
    return canonical[key]


def save_common_span_groups(
    common_span_groups: Dict[str, Dict],
    output_path: str
):
    """Save common span merged groups to JSON file."""
    output_data = []
    
    # Sort by total frequency
    sorted_groups = sorted(
        common_span_groups.items(),
        key=lambda x: x[1]['total_frequency'],
        reverse=True
    )
    
    for span_key, info in sorted_groups:
        group_data = {
            "common_span": info["common_span"],
            "total_frequency": info["total_frequency"],
            "num_original_groups": len(info["original_groups"]),
            "num_variants": len(info["all_variants"]),
            "original_groups": info["original_groups"],
            "all_variants": info["all_variants"]
        }
        output_data.append(group_data)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"Saved common span groups to {output_path}")


def apply_ngram_merging_to_transactions(
    transactions: List[Set[Tuple[int, ...]]],
    ngram_to_representative: Dict[Tuple[int, ...], Tuple[int, ...]]
) -> List[Set[Tuple[int, ...]]]:
    """
    Apply n-gram merging to transactions by replacing n-grams with their representatives.
    
    Args:
        transactions: List of sets of n-gram tuples
        ngram_to_representative: Mapping from n-gram to its representative
        
    Returns:
        New list of transactions with merged n-grams
    """
    merged_transactions = []
    for t in transactions:
        merged_t = set()
        for ngram in t:
            if ngram in ngram_to_representative:
                merged_t.add(ngram_to_representative[ngram])
            else:
                merged_t.add(ngram)
        merged_transactions.append(merged_t)
    return merged_transactions


def longest_common_substring(strings: List[str]) -> str:
    """Find the longest common substring among all strings."""
    if not strings:
        return ""
    if len(strings) == 1:
        return strings[0]
    
    # Start with the shortest string to optimize
    shortest = min(strings, key=len)
    n = len(shortest)
    
    # Try all substrings of the shortest string, starting from longest
    for length in range(n, 0, -1):
        for start in range(n - length + 1):
            candidate = shortest[start:start + length]
            if all(candidate in s for s in strings):
                return candidate
    
    return ""


def get_common_span_for_group(merge_group: Dict, tokenizer) -> str:
    """Get the common span for a merge group."""
    variant_strings = [
        ngram_to_string(ng, tokenizer) 
        for ng, _ in merge_group['variants']
    ]
    return longest_common_substring(variant_strings).strip()


def compute_support(itemset: FrozenSet, transactions: List[Set]) -> float:
    """
    Compute the support of an itemset across all transactions.
    
    Args:
        itemset: Set of items (n-grams)
        transactions: List of sets (each set contains n-grams from one CoT)
        
    Returns:
        Support value (fraction of transactions containing the itemset)
    """
    count = sum(1 for t in transactions if itemset.issubset(t))
    return count / len(transactions) if transactions else 0.0


def compute_support_count(itemset: FrozenSet, transactions: List[Set]) -> int:
    """
    Compute the support count of an itemset across all transactions.
    
    Args:
        itemset: Set of items (n-grams)
        transactions: List of sets (each set contains n-grams from one CoT)
        
    Returns:
        Number of transactions containing the itemset
    """
    return sum(1 for t in transactions if itemset.issubset(t))


def apriori_gen(frequent_k_minus_1: List[FrozenSet], k: int) -> List[FrozenSet]:
    """
    Generate candidate k-itemsets from frequent (k-1)-itemsets.
    Uses the Apriori property: all subsets of a frequent itemset must be frequent.
    
    Args:
        frequent_k_minus_1: List of frequent (k-1)-itemsets
        k: Size of candidate itemsets to generate
        
    Returns:
        List of candidate k-itemsets
    """
    candidates = []
    frequent_set = set(frequent_k_minus_1)
    n = len(frequent_k_minus_1)
    
    # Convert to sorted lists for efficient joining
    frequent_list = [sorted(list(fs)) for fs in frequent_k_minus_1]
    
    for i in range(n):
        for j in range(i + 1, n):
            # Join two (k-1)-itemsets if their first k-2 items match
            l1, l2 = frequent_list[i], frequent_list[j]
            
            if l1[:-1] == l2[:-1]:  # First k-2 items are the same
                # Create new candidate
                new_candidate = frozenset(l1 + [l2[-1]])
                
                # Pruning: check if all (k-1)-subsets are frequent
                all_subsets_frequent = True
                for item in new_candidate:
                    subset = new_candidate - {item}
                    if subset not in frequent_set:
                        all_subsets_frequent = False
                        break
                
                if all_subsets_frequent:
                    candidates.append(new_candidate)
    
    return candidates


def mine_frequent_itemsets_apriori(
    transactions: List[Set],
    min_support: float,
    max_size: int = 3,
    min_size: int = 2,
    verbose: bool = True
) -> Dict[int, List[Tuple[FrozenSet, float, int]]]:
    """
    Mine frequent itemsets using the Apriori algorithm.
    
    Args:
        transactions: List of transactions (each is a set of items/n-grams)
        min_support: Minimum support threshold (0-1)
        max_size: Maximum size of itemsets to mine
        min_size: Minimum size of itemsets to return (default 2 for co-occurrence)
        verbose: Whether to print progress
        
    Returns:
        Dictionary mapping itemset size to list of (itemset, support, count) tuples
    """
    n_transactions = len(transactions)
    min_count = int(min_support * n_transactions)
    
    if verbose:
        print(f"  Mining with min_support={min_support} (min_count={min_count}/{n_transactions})")
    
    # Find frequent 1-itemsets
    item_counts = Counter()
    for t in transactions:
        for item in t:
            item_counts[item] += 1
    
    frequent_1 = [
        frozenset([item]) 
        for item, count in item_counts.items() 
        if count >= min_count
    ]
    
    if verbose:
        print(f"  Found {len(frequent_1)} frequent 1-itemsets")
    
    if not frequent_1:
        return {}
    
    # Build frequent itemsets incrementally
    all_frequent = {}
    current_frequent = frequent_1
    
    # Store 1-itemsets if min_size is 1
    if min_size == 1:
        frequent_1_with_stats = [
            (itemset, item_counts[list(itemset)[0]] / n_transactions, item_counts[list(itemset)[0]])
            for itemset in frequent_1
        ]
        all_frequent[1] = sorted(frequent_1_with_stats, key=lambda x: x[2], reverse=True)
    
    for k in range(2, max_size + 1):
        # Generate candidates
        candidates = apriori_gen(current_frequent, k)
        
        if not candidates:
            if verbose:
                print(f"  No candidates for size {k}, stopping")
            break
        
        if verbose:
            print(f"  Generated {len(candidates)} candidates for size {k}")
        
        # Count support for each candidate
        candidate_counts = defaultdict(int)
        for t in transactions:
            for candidate in candidates:
                if candidate.issubset(t):
                    candidate_counts[candidate] += 1
        
        # Filter by min_support
        frequent_k = [
            (itemset, count / n_transactions, count)
            for itemset, count in candidate_counts.items()
            if count >= min_count
        ]
        
        if not frequent_k:
            if verbose:
                print(f"  No frequent itemsets of size {k}, stopping")
            break
        
        # Store if meets min_size requirement
        if k >= min_size:
            all_frequent[k] = sorted(frequent_k, key=lambda x: x[2], reverse=True)
        
        # Prepare for next iteration
        current_frequent = [fs for fs, _, _ in frequent_k]
        
        if verbose:
            print(f"  Found {len(frequent_k)} frequent {k}-itemsets")
    
    return all_frequent


def mine_frequent_itemsets_direct(
    transactions: List[Set],
    min_support: float,
    max_size: int = 3,
    min_size: int = 2,
    top_k_items: int = 500,
    verbose: bool = True
) -> Dict[int, List[Tuple[FrozenSet, float, int]]]:
    """
    Mine frequent itemsets by directly counting combinations.
    More memory efficient for small max_size values.
    
    Args:
        transactions: List of transactions (each is a set of items/n-grams)
        min_support: Minimum support threshold (0-1)
        max_size: Maximum size of itemsets to mine
        min_size: Minimum size of itemsets to return
        top_k_items: Only consider the top k most frequent items (for efficiency)
        verbose: Whether to print progress
        
    Returns:
        Dictionary mapping itemset size to list of (itemset, support, count) tuples
    """
    n_transactions = len(transactions)
    min_count = int(min_support * n_transactions)
    
    if verbose:
        print(f"  Mining with min_support={min_support} (min_count={min_count}/{n_transactions})")
    
    # Find frequent 1-itemsets
    item_counts = Counter()
    for t in transactions:
        for item in t:
            item_counts[item] += 1
    
    # Get top k frequent items
    frequent_items = [
        item for item, count in item_counts.most_common(top_k_items)
        if count >= min_count
    ]
    
    if verbose:
        print(f"  Found {len(frequent_items)} frequent items (limited to top {top_k_items})")
    
    if len(frequent_items) < min_size:
        return {}
    
    # Filter transactions to only include frequent items
    frequent_items_set = set(frequent_items)
    filtered_transactions = [
        t.intersection(frequent_items_set) for t in transactions
    ]
    
    all_frequent = {}
    
    # Mine itemsets of each size
    for k in range(min_size, max_size + 1):
        if verbose:
            n_combinations = len(list(combinations(frequent_items[:100], k))) if len(frequent_items) > 100 else len(list(combinations(frequent_items, k)))
            print(f"  Mining {k}-itemsets...")
        
        # Count all k-combinations that appear in transactions
        itemset_counts = Counter()
        
        for t in filtered_transactions:
            if len(t) >= k:
                for combo in combinations(t, k):
                    itemset_counts[frozenset(combo)] += 1
        
        # Filter by min_support
        frequent_k = [
            (itemset, count / n_transactions, count)
            for itemset, count in itemset_counts.items()
            if count >= min_count
        ]
        
        if frequent_k:
            all_frequent[k] = sorted(frequent_k, key=lambda x: x[2], reverse=True)
            if verbose:
                print(f"  Found {len(frequent_k)} frequent {k}-itemsets")
        else:
            if verbose:
                print(f"  No frequent {k}-itemsets found")
    
    return all_frequent


def analyze_patterns_with_validation(
    patterns: Dict[int, List[Tuple[FrozenSet, float, int]]],
    transactions: List[Set],
    validation_data: List[Dict],
    tokenizer,
    score_field: str = "score"
) -> Dict[int, List[Dict]]:
    """
    Analyze patterns with validation accuracy.
    
    Args:
        patterns: Dictionary of frequent itemsets by size
        transactions: List of n-gram sets for each CoT
        validation_data: List of validation records
        tokenizer: Tokenizer for converting n-grams to strings
        score_field: Field name for score
        
    Returns:
        Dictionary with analysis results for each pattern size
    """
    results = {}
    
    for size, itemsets in patterns.items():
        size_results = []
        
        for itemset, support, count in itemsets:
            # Find which CoTs contain this pattern
            containing_indices = [
                i for i, t in enumerate(transactions) 
                if itemset.issubset(t)
            ]
            
            # Calculate accuracy for CoTs containing this pattern
            if containing_indices:
                correct = sum(
                    1 for i in containing_indices 
                    if validation_data[i].get(score_field, 0) > 0.9
                )
                accuracy = correct / len(containing_indices)
            else:
                correct = 0
                accuracy = 0.0
            
            # Convert n-grams to strings with size info
            ngram_strings = [
                ngram_to_string(ngram, tokenizer) 
                for ngram in itemset
            ]
            ngram_sizes = [len(ng) for ng in itemset]
            
            size_results.append({
                "pattern": ngram_strings,
                "ngram_sizes": ngram_sizes,
                "support": support,
                "count": count,
                "accuracy": accuracy,
                "correct": correct,
                "pattern_tokens": [list(ng) for ng in itemset]
            })
        
        results[size] = size_results
    
    return results


def print_patterns(
    patterns: Dict[int, List[Tuple[FrozenSet, float, int]]],
    tokenizer,
    top_k: int = 20
):
    """Print the mined patterns."""
    for size, itemsets in sorted(patterns.items()):
        print(f"\n{'='*110}")
        print(f"Top {top_k} frequent {size}-itemsets (co-occurring n-gram patterns):")
        print(f"{'='*110}")
        print(f"{'Rank':<6} {'Support':<10} {'Count':<10} {'Sizes':<12} {'Pattern'}")
        print(f"{'-'*110}")
        
        for i, (itemset, support, count) in enumerate(itemsets[:top_k], 1):
            # Convert n-grams to strings with size info
            ngram_strings = [repr(ngram_to_string(ng, tokenizer)) for ng in itemset]
            ngram_sizes = [len(ng) for ng in itemset]
            sizes_str = ",".join(str(s) for s in sorted(ngram_sizes))
            pattern_str = " + ".join(ngram_strings)
            # Truncate if too long
            if len(pattern_str) > 60:
                pattern_str = pattern_str[:57] + "..."
            print(f"{i:<6} {support:<10.4f} {count:<10} {sizes_str:<12} {pattern_str}")


def print_patterns_with_validation(
    results: Dict[int, List[Dict]],
    top_k: int = 20,
    min_count: int = 5
):
    """Print patterns with validation accuracy."""
    for size, patterns in sorted(results.items()):
        print(f"\n{'='*130}")
        print(f"Top {top_k} frequent {size}-itemsets by support:")
        print(f"{'='*130}")
        print(f"{'Rank':<6} {'Support':<10} {'Count':<10} {'Accuracy':<10} {'Correct':<10} {'Sizes':<12} {'Pattern'}")
        print(f"{'-'*130}")
        
        for i, p in enumerate(patterns[:top_k], 1):
            pattern_str = " + ".join(repr(s) for s in p["pattern"])
            sizes_str = ",".join(str(s) for s in sorted(p.get("ngram_sizes", [])))
            if len(pattern_str) > 50:
                pattern_str = pattern_str[:47] + "..."
            print(f"{i:<6} {p['support']:<10.4f} {p['count']:<10} {p['accuracy']:<10.4f} {p['correct']:<10} {sizes_str:<12} {pattern_str}")
        
        # Also show by accuracy (with min count)
        high_acc = [p for p in patterns if p["count"] >= min_count]
        high_acc.sort(key=lambda x: x["accuracy"], reverse=True)
        
        print(f"\nTop {top_k} {size}-itemsets by accuracy (min {min_count} occurrences):")
        print(f"{'Rank':<6} {'Support':<10} {'Count':<10} {'Accuracy':<10} {'Sizes':<12} {'Pattern'}")
        print(f"{'-'*130}")
        
        for i, p in enumerate(high_acc[:top_k], 1):
            pattern_str = " + ".join(repr(s) for s in p["pattern"])
            sizes_str = ",".join(str(s) for s in sorted(p.get("ngram_sizes", [])))
            if len(pattern_str) > 60:
                pattern_str = pattern_str[:57] + "..."
            print(f"{i:<6} {p['support']:<10.4f} {p['count']:<10} {p['accuracy']:<10.4f} {sizes_str:<12} {pattern_str}")
        
        # Show low accuracy patterns
        low_acc = [p for p in patterns if p["count"] >= min_count]
        low_acc.sort(key=lambda x: x["accuracy"])
        
        print(f"\nTop {top_k} {size}-itemsets by lowest accuracy (min {min_count} occurrences):")
        print(f"{'Rank':<6} {'Support':<10} {'Count':<10} {'Accuracy':<10} {'Sizes':<12} {'Pattern'}")
        print(f"{'-'*130}")
        
        for i, p in enumerate(low_acc[:top_k], 1):
            pattern_str = " + ".join(repr(s) for s in p["pattern"])
            sizes_str = ",".join(str(s) for s in sorted(p.get("ngram_sizes", [])))
            if len(pattern_str) > 60:
                pattern_str = pattern_str[:57] + "..."
            print(f"{i:<6} {p['support']:<10.4f} {p['count']:<10} {p['accuracy']:<10.4f} {sizes_str:<12} {pattern_str}")


def save_patterns(
    patterns: Dict[int, List[Tuple[FrozenSet, float, int]]],
    tokenizer,
    output_path: str
):
    """Save mined patterns to JSON file."""
    output_data = {}
    
    for size, itemsets in patterns.items():
        size_data = []
        for itemset, support, count in itemsets:
            ngram_strings = [ngram_to_string(ng, tokenizer) for ng in itemset]
            ngram_sizes = [len(ng) for ng in itemset]
            size_data.append({
                "pattern": ngram_strings,
                "ngram_sizes": ngram_sizes,
                "support": support,
                "count": count,
                "pattern_tokens": [list(ng) for ng in itemset]
            })
        output_data[f"size_{size}"] = size_data
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"Saved patterns to {output_path}")


def save_patterns_with_validation(
    results: Dict[int, List[Dict]],
    metadata: Dict,
    output_path: str
):
    """Save patterns with validation analysis to JSON file."""
    output_data = {
        "metadata": metadata,
        "patterns": {}
    }
    
    for size, patterns in results.items():
        sorted_patterns = sorted(patterns, key=lambda x: x["accuracy"])
        output_data["patterns"][f"size_{size}"] = sorted_patterns
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"Saved pattern analysis to {output_path}")


def save_merge_groups(
    merge_groups: Dict[Tuple[int, ...], Dict],
    tokenizer,
    output_path: str
):
    """Save merge group information to JSON file."""
    output_data = []
    
    # Sort by merged frequency
    sorted_groups = sorted(
        merge_groups.items(),
        key=lambda x: x[1]['merged_frequency'],
        reverse=True
    )
    
    for rep_ngram, info in sorted_groups:
        # Check if we have similarity scores (from semantic merge)
        has_similarities = 'variant_similarities' in info
        
        variants_data = []
        for i, (ng, freq) in enumerate(info['variants']):
            variant_entry = {
                "ngram": ngram_to_string(ng, tokenizer),
                "tokens": list(ng),
                "frequency": freq
            }
            if has_similarities and i < len(info['variant_similarities']):
                variant_entry["similarity"] = info['variant_similarities'][i]
            variants_data.append(variant_entry)
        
        group_data = {
            "representative": ngram_to_string(rep_ngram, tokenizer),
            "representative_tokens": list(rep_ngram),
            "merged_frequency": info['merged_frequency'],
            "num_variants": len(info['variants']),
            "variants": variants_data
        }
        
        # Add cluster_id if present (from clustered semantic merge)
        if 'cluster_id' in info:
            group_data["cluster_id"] = int(info['cluster_id'])
        
        # Add common span if there are multiple variants
        if len(info['variants']) > 1:
            variant_strings = [ngram_to_string(ng, tokenizer) for ng, _ in info['variants']]
            common = longest_common_substring(variant_strings).strip()
            if common:
                group_data["common_span"] = common
        
        output_data.append(group_data)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"Saved merge groups to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Mine high-frequency CoT patterns (co-occurring n-grams)'
    )
    
    # Input/output arguments
    parser.add_argument('--checkpoint_dir', type=str, 
                        default='checkpoints/gsm8k/OLMo-2-0425-1B-Base_grpo_gsm8k',
                        help='Path to checkpoint directory')
    parser.add_argument('--input_file', type=str, default=None,
                        help='Path to input JSONL file (supports rollout format: dataset/input/rollouts per line)')
    parser.add_argument('--rollout_format', action='store_true',
                        help='Force input_file to be read as rollout JSONL (dataset/input/rollouts); default is auto-detect')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Path to output directory')
    parser.add_argument('--step', type=int, default=210,
                        help='Step number (default: 210)')
    parser.add_argument('--validation_k', type=int, default=3,
                        help='Number of validation files to load (default: 3)')
    parser.add_argument('--split', type=str, default='val',
                        help='val or train')
    
    # N-gram arguments
    parser.add_argument('--n_min', type=int, default=4,
                        help='Minimum size of n-grams (default: 4)')
    parser.add_argument('--n_max', type=int, default=6,
                        help='Maximum size of n-grams (default: 6)')
    parser.add_argument('--tokenizer', type=str, default='meta-llama/Llama-2-7b-hf',
                        help='Hugging Face tokenizer name')
    parser.add_argument('--filter_ngrams', action='store_true',
                        help='Filter out non-informative n-grams')
    
    # Span extraction arguments
    parser.add_argument('--start_tag', type=str, default='<think>',
                        help='Starting tag to extract span (e.g., <think>)')
    parser.add_argument('--end_tag', type=str, default='</think>',
                        help='Ending tag to extract span (e.g., </think>)')
    parser.add_argument('--cot_field', type=str, default="output",
                        help='Field to extract from JSONL')
    parser.add_argument('--score_field', type=str, default="score",
                        help='Field for score')
    parser.add_argument('--remove_repetitions', action='store_true',
                        help='Detect and collapse consecutive repetitive patterns in rollout/CoT text (e.g. repeated phrases) before mining')
    parser.add_argument('--min_repeat_count', type=int, default=3,
                        help='Minimum consecutive repeats to collapse when --remove_repetitions (default: 3)')
    parser.add_argument('--max_repeat_phrase_len', type=int, default=200,
                        help='Max length (chars) of repeating unit when --remove_repetitions (default: 200)')
    
    # Masking arguments (optional preprocessing step)
    parser.add_argument('--mask_question', action='store_true',
                        help='Mask question-specific non-stop tokens in CoTs before mining')
    parser.add_argument('--mask_math', action='store_true',
                        help='Mask math expressions in CoTs before mining')
    parser.add_argument('--mask_code', action='store_true',
                        help='Mask code spans in CoTs before mining')
    parser.add_argument('--question_field', type=str, default="prompt",
                        help='Field containing the question text (default: prompt)')
    parser.add_argument('--mask_token', type=str, default=MASK_TOKEN,
                        help=f'Token to use for masking (default: {MASK_TOKEN})')
    
    # Pattern mining arguments
    parser.add_argument('--min_support', type=float, default=0.1,
                        help='Minimum support threshold (0-1, default: 0.1)')
    parser.add_argument('--max_pattern_size', type=int, default=3,
                        help='Maximum number of n-grams in a pattern (default: 3)')
    parser.add_argument('--min_pattern_size', type=int, default=2,
                        help='Minimum number of n-grams in a pattern (default: 2)')
    parser.add_argument('--top_k_items', type=int, default=10000,
                        help='Consider only top k frequent n-grams (default: 500)')
    parser.add_argument('--algorithm', type=str, choices=['apriori', 'direct'], 
                        default='direct',
                        help='Mining algorithm (default: direct)')
    
    # Merge similar n-grams arguments (string-based)
    parser.add_argument('--merge_similar', action='store_true',
                        help='Merge similar n-grams based on string similarity before pattern mining')
    parser.add_argument('--similarity_threshold', type=float, default=0.85,
                        help='Similarity threshold for merging (0-1, default: 0.85)')
    parser.add_argument('--top_m_merge', type=int, default=10000,
                        help='Only merge top m most frequent n-grams (default: 1000)')
    
    # Semantic merge arguments (embedding-based, more aggressive)
    parser.add_argument('--semantic_merge', action='store_true',
                        help='Merge n-grams based on semantic similarity using text embeddings (more aggressive)')
    parser.add_argument('--embedding_model', type=str, default='all-MiniLM-L6-v2',
                        help='Sentence-transformers model for semantic embeddings (default: all-MiniLM-L6-v2)')
    parser.add_argument('--semantic_threshold', type=float, default=0.8,
                        help='Cosine similarity threshold for semantic merging (0-1, default: 0.8)')
    parser.add_argument('--semantic_method', type=str, choices=['greedy', 'clustered'], 
                        default='greedy',
                        help='Semantic merge method: greedy (fast) or clustered (agglomerative, default: greedy)')
    
    # Common span merge (additional aggregation step)
    parser.add_argument('--common_span_merge', action='store_true',
                        help='After initial merging, further merge groups by their common substring span')
    
    # Analysis arguments
    parser.add_argument('--analyze_validation', action='store_true',
                        help='Analyze pattern accuracy on validation data')
    parser.add_argument('--top_k', type=int, default=50,
                        help='Number of top patterns to display (default: 20)')
    parser.add_argument('--min_count', type=int, default=5,
                        help='Minimum count for accuracy statistics (default: 5)')
    
    args = parser.parse_args()
    
    # Set up output directory and run identifier for filename
    if args.input_file:
        input_paths = [args.input_file] if isinstance(args.input_file, str) else args.input_file
        first_path = input_paths[0]
        output_dir = (os.path.abspath(os.path.dirname(first_path))
                      if not args.output_dir else args.output_dir)
        run_suffix = _sanitize_data_source_for_path(Path(first_path).stem)
    else:
        output_dir = args.output_dir if args.output_dir else args.checkpoint_dir
        run_suffix = args.split
    os.makedirs(output_dir, exist_ok=True)
    
    # Validate n-gram range
    if args.n_min > args.n_max:
        print(f"Error: n_min ({args.n_min}) must be <= n_max ({args.n_max})")
        return
    
    # Build output filename (includes params + run identifier: input file stem or val/train)
    filename_parts = [f'patterns_n{args.n_min}-{args.n_max}_step{args.step}']
    filename_parts.append(f'sup{args.min_support}')
    filename_parts.append(f'size{args.min_pattern_size}-{args.max_pattern_size}')
    
    if args.start_tag and args.end_tag:
        start_clean = args.start_tag.replace('<', '').replace('>', '').replace('/', '')
        end_clean = args.end_tag.replace('<', '').replace('>', '').replace('/', '')
        filename_parts.append(f'span_{start_clean}_to_{end_clean}')
    
    if args.filter_ngrams:
        filename_parts.append('filtered')
    if args.mask_question or args.mask_math or args.mask_code:
        mask_parts = []
        if args.mask_question:
            mask_parts.append('q')
        if args.mask_math:
            mask_parts.append('m')
        if args.mask_code:
            mask_parts.append('c')
        filename_parts.append(f'mask_{"".join(mask_parts)}')
    if args.merge_similar:
        filename_parts.append(f'merged{args.similarity_threshold}')
    if args.semantic_merge:
        filename_parts.append(f'semantic{args.semantic_threshold}_{args.semantic_method}')
    if args.common_span_merge:
        filename_parts.append('cspan')
    if args.analyze_validation:
        filename_parts.append('acc')
    filename_parts.append(run_suffix)
    
    base_filename = '_'.join(filename_parts)
    base_output_json_path = os.path.join(output_dir, base_filename + '.json')
    
    # Load full records (to group by data source and extract CoT per record)
    if args.input_file:
        validation_dir = None
        print(f"Loading data from {args.input_file}...")
        input_paths = [args.input_file] if isinstance(args.input_file, str) else args.input_file
        first_path = input_paths[0]
        use_rollout = args.rollout_format or _is_rollout_format_jsonl(first_path)
        if use_rollout:
            print("Using rollout-style JSONL (dataset/input/rollouts); flattening to one record per rollout.")
            full_records = load_rollout_jsonl(jsonl_paths=input_paths)
        else:
            full_records = load_validation_data(
                jsonl_paths=args.input_file,
                field=None
            )
    else:
        if args.split == 'val':
            validation_dir = Path(args.checkpoint_dir) / 'validation_data'
        else:
            validation_dir = Path(args.checkpoint_dir) / 'rollout_data'
        print(f"Loading data from {validation_dir}...")
        full_records = load_validation_data(
            validation_dir=validation_dir,
            num_steps=args.step,
            k=args.validation_k,
            field=None
        )
    
    # Group by data source: use logged data_source if present, else infer from prompt
    by_source = defaultdict(list)
    prompt_candidates = ("input", "prompt", args.question_field)
    skipped_repeat = 0
    for record in full_records:
        data_source = get_data_source_from_record(
            record,
            question_field=args.question_field,
            prompt_field_candidates=prompt_candidates,
        )
        cot = extract_cot_from_record(
            record,
            cot_field=args.cot_field,
            start_tag=args.start_tag,
            end_tag=args.end_tag,
            remove_repetitions=args.remove_repetitions,
            min_repeat_count=args.min_repeat_count,
            max_repeat_phrase_len=args.max_repeat_phrase_len,
        )
        if not cot:
            continue
        question = _get_question_from_record(record, args.question_field)
        if question and _output_repeats_input(question, cot):
            skipped_repeat += 1
            continue
        by_source[data_source].append((record, cot))
    
    if skipped_repeat > 0:
        print(f"Skipped {skipped_repeat} record(s) where output largely repeated the input.")
    
    if not by_source:
        print("No records with valid CoT spans found.")
        return
    
    total_spans = sum(len(g) for g in by_source.values())
    print(f"Loaded {total_spans} CoT spans across {len(by_source)} data source(s):")
    for src in sorted(by_source.keys()):
        print(f"  {src}: {len(by_source[src])} spans")
    
    # Load tokenizer once (shared across all data sources)
    print(f"\nLoading tokenizer: {args.tokenizer}...")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    
    for data_source, group in by_source.items():
        # Per-source data: outputs and questions are 1:1 (one CoT per record)
        outputs = [cot for _, cot in group]
        questions = [
            (r.get(args.question_field) or r.get("input") or "")
            for r, _ in group
        ]
        validation_data = [r for r, _ in group]
        source_suffix = _sanitize_data_source_for_path(data_source)
        output_json_path = os.path.join(
            output_dir,
            base_filename + "_" + source_suffix + ".json"
        )
        print(f"\n--- Mining patterns for data source: {data_source} ({len(outputs)} spans) ---")
        
        # Apply masking if requested (questions already set from group)
        if args.mask_question or args.mask_math or args.mask_code:
            print(f"\nApplying masking to CoTs...")
            mask_desc = []
            if args.mask_question:
                mask_desc.append("question tokens")
            if args.mask_math:
                mask_desc.append("math expressions")
            if args.mask_code:
                mask_desc.append("code spans")
            print(f"  Masking: {', '.join(mask_desc)}")
        
        # Apply masking
        if args.mask_question or args.mask_math or args.mask_code:
            outputs = mask_cots_batch(
                outputs,
                questions=questions,
                tokenizer=tokenizer,
                mask_question_tokens=args.mask_question,
                mask_math=args.mask_math,
                mask_code=args.mask_code,
                mask_token=args.mask_token,
                verbose=True
            )
        
        # Tokenize outputs
        print(f"\nTokenizing outputs...")
        tokenized_outputs = []
        for output in outputs:
            tokens = tokenizer.encode(output, add_special_tokens=False)
            tokenized_outputs.append(tokens)
        total_tokens = sum(len(t) for t in tokenized_outputs)
        print(f"Total tokens: {total_tokens}")
        
        # Extract n-gram sets from each CoT; drop n-grams that are just input (question) repetition
        if args.n_min == args.n_max:
            print(f"\nExtracting {args.n_min}-gram sets from each CoT...")
        else:
            print(f"\nExtracting {args.n_min}-gram to {args.n_max}-gram sets from each CoT...")
        transactions = []
        for i, tokens in enumerate(tokenized_outputs):
            ngram_set = extract_ngram_set(
                tokens, args.n_min, args.n_max, tokenizer,
                filter_ngrams=args.filter_ngrams
            )
            if i < len(questions) and questions[i].strip():
                ngram_set = filter_ngrams_repeated_from_input(ngram_set, questions[i], tokenizer)
            transactions.append(ngram_set)
        
        # Statistics
        all_ngrams = set()
        for t in transactions:
            all_ngrams.update(t)
        avg_ngrams_per_cot = sum(len(t) for t in transactions) / len(transactions)
        print(f"Total unique n-grams: {len(all_ngrams)}")
        print(f"Average n-grams per CoT: {avg_ngrams_per_cot:.1f}")
        
        # Show distribution by n-gram size
        if args.n_min != args.n_max:
            ngram_size_counts = Counter(len(ng) for ng in all_ngrams)
            print("N-gram distribution by size:")
            for n in range(args.n_min, args.n_max + 1):
                count = ngram_size_counts.get(n, 0)
                print(f"  {n}-grams: {count}")
        
        # Merge similar n-grams if requested
        merge_groups = None
        ngram_to_representative = None
        
        # Semantic merging (more aggressive, embedding-based)
        if args.semantic_merge:
            print(f"\nMerging n-grams by semantic similarity (threshold: {args.semantic_threshold})...")
            print(f"  Model: {args.embedding_model}")
            print(f"  Method: {args.semantic_method}")
            
            # Count n-gram frequencies across all transactions
            ngram_freq = Counter()
            for t in transactions:
                for ngram in t:
                    ngram_freq[ngram] += 1
            
            # Semantic merge
            if args.semantic_method == 'clustered':
                ngram_to_representative, merge_groups = merge_similar_ngrams_semantic_clustered(
                    ngram_freq,
                    tokenizer,
                    embedding_model=args.embedding_model,
                    similarity_threshold=args.semantic_threshold,
                    top_m=args.top_m_merge,
                    verbose=True
                )
            else:  # greedy
                ngram_to_representative, merge_groups = merge_similar_ngrams_semantic(
                    ngram_freq,
                    tokenizer,
                    embedding_model=args.embedding_model,
                    similarity_threshold=args.semantic_threshold,
                    top_m=args.top_m_merge,
                    verbose=True
                )
            
            # Apply merging to transactions
            print("  Applying semantic merging to transactions...")
            transactions = apply_ngram_merging_to_transactions(
                transactions, ngram_to_representative
            )
            
            # Update statistics
            all_ngrams = set()
            for t in transactions:
                all_ngrams.update(t)
            avg_ngrams_per_cot = sum(len(t) for t in transactions) / len(transactions)
            print(f"  After semantic merging - unique n-grams: {len(all_ngrams)}, avg per CoT: {avg_ngrams_per_cot:.1f}")
        
        # String-based merging (less aggressive)
        elif args.merge_similar:
            print(f"\nMerging similar n-grams by string similarity (threshold: {args.similarity_threshold})...")
            
            # Count n-gram frequencies across all transactions
            ngram_freq = Counter()
            for t in transactions:
                for ngram in t:
                    ngram_freq[ngram] += 1
            
            # Merge similar n-grams
            ngram_to_representative, merge_groups = merge_similar_ngrams(
                ngram_freq,
                tokenizer,
                similarity_threshold=args.similarity_threshold,
                top_m=args.top_m_merge,
                verbose=True
            )
            
            # Apply merging to transactions
            print("  Applying merging to transactions...")
            transactions = apply_ngram_merging_to_transactions(
                transactions, ngram_to_representative
            )
            
            # Update statistics
            all_ngrams = set()
            for t in transactions:
                all_ngrams.update(t)
            avg_ngrams_per_cot = sum(len(t) for t in transactions) / len(transactions)
            print(f"  After merging - unique n-grams: {len(all_ngrams)}, avg per CoT: {avg_ngrams_per_cot:.1f}")
        
        # Mine frequent patterns
        print(f"\nMining frequent co-occurring n-gram patterns...")
        print(f"  Algorithm: {args.algorithm}")
        print(f"  Min support: {args.min_support}")
        print(f"  Pattern size: {args.min_pattern_size} to {args.max_pattern_size}")
        
        if args.algorithm == 'apriori':
            patterns = mine_frequent_itemsets_apriori(
                transactions,
                min_support=args.min_support,
                max_size=args.max_pattern_size,
                min_size=args.min_pattern_size,
                verbose=True
            )
        else:
            patterns = mine_frequent_itemsets_direct(
                transactions,
                min_support=args.min_support,
                max_size=args.max_pattern_size,
                min_size=args.min_pattern_size,
                top_k_items=args.top_k_items,
                verbose=True
            )
        
        if not patterns:
            print(f"\nNo frequent patterns found for {data_source}. Try lowering min_support.")
            continue
        
        # Analyze with validation if requested
        if args.analyze_validation:
            print(f"\nAnalyzing patterns with validation data...")
            
            # Calculate overall accuracy
            total_correct = sum(1 for item in validation_data if item.get(args.score_field, 0) > 0.9)
            overall_accuracy = total_correct / len(validation_data) if validation_data else 0.0
            print(f"Overall validation accuracy: {overall_accuracy:.4f} ({total_correct}/{len(validation_data)})")
            
            results = analyze_patterns_with_validation(
                patterns, transactions, validation_data, tokenizer, args.score_field
            )
            
            # Print results
            print_patterns_with_validation(results, args.top_k, args.min_count)
            
            # Save results
            metadata = {
                "n_min": args.n_min,
                "n_max": args.n_max,
                "step": args.step,
                "min_support": args.min_support,
                "max_pattern_size": args.max_pattern_size,
                "min_pattern_size": args.min_pattern_size,
                "algorithm": args.algorithm,
                "data_source": data_source,
                "total_cots": len(transactions),
                "total_unique_ngrams": len(all_ngrams),
                "overall_accuracy": overall_accuracy,
                "filter_ngrams": args.filter_ngrams,
                "mask_question": args.mask_question,
                "mask_math": args.mask_math,
                "mask_code": args.mask_code,
                "question_field": args.question_field if args.mask_question else None,
                "mask_token": args.mask_token if (args.mask_question or args.mask_math or args.mask_code) else None,
                "merge_similar": args.merge_similar,
                "similarity_threshold": args.similarity_threshold if args.merge_similar else None,
                "semantic_merge": args.semantic_merge,
                "semantic_threshold": args.semantic_threshold if args.semantic_merge else None,
                "embedding_model": args.embedding_model if args.semantic_merge else None,
                "semantic_method": args.semantic_method if args.semantic_merge else None,
                "num_merge_groups": len(merge_groups) if merge_groups else None
            }
            save_patterns_with_validation(results, metadata, output_json_path)
        else:
            # Print results
            print_patterns(patterns, tokenizer, args.top_k)
            
            # Save results
            save_patterns(patterns, tokenizer, output_json_path)
        
        # Save merge groups if merging was applied
        if (args.merge_similar or args.semantic_merge) and merge_groups:
            merge_groups_path = output_json_path.replace('.json', '_merge_groups.json')
            save_merge_groups(merge_groups, tokenizer, merge_groups_path)
            
            # Apply common span merging if requested
            if args.common_span_merge:
                print(f"\nApplying common span merging...")
                common_span_groups = merge_ngrams_by_common_span(merge_groups, tokenizer)
                print(f"  Merged {len(merge_groups)} groups into {len(common_span_groups)} common span groups")
                
                # Show some examples
                multi_variant_groups = [
                    (span, info) for span, info in common_span_groups.items()
                    if len(info['original_groups']) > 1
                ]
                if multi_variant_groups:
                    print(f"  Groups with multiple original groups: {len(multi_variant_groups)}")
                    sorted_groups = sorted(
                        multi_variant_groups,
                        key=lambda x: x[1]['total_frequency'],
                        reverse=True
                    )
                    for span, info in sorted_groups[:5]:
                        print(f"    {repr(span)}: {len(info['original_groups'])} groups, freq={info['total_frequency']}")
                
                # Save common span groups
                common_span_path = output_json_path.replace('.json', '_common_span_groups.json')
                save_common_span_groups(common_span_groups, common_span_path)
    
    print("\nDone!")


if __name__ == '__main__':
    main()
