#!/usr/bin/env python3
"""
Generate k rollouts per input for a given LM and dataset, verify correctness, and write JSONL.

Supports:
  - openai/gsm8k (config 'main', split train or test): math QA; correctness via normalized answer match or GPT verifier.
  - cais/mmlu (split auxiliary_train, test, etc.): multiple choice; correctness via option letter.
  - rasbt/math_full_minus_math500 (split train): MATH-style problems; correctness via normalized match or GPT verifier.
  - allenai/RLVR-GSM-MATH-IF-Mixed-Constraints (split train): RLVR mix (GSM8k, MATH, IF); uses preformatted messages and ground_truth.

Optional GPT-based verifier (from evaluation/simple-evals): use --use_gpt_verifier with a running vLLM (or OpenAI-compatible) server to judge equivalence of math answers via check_equality.

Usage:
  python mining/generate_rollouts.py \
    --model_path Qwen/Qwen3-4B \
    --dataset openai/gsm8k \
    --split train \
    --k 4 \
    --output rollouts_gsm8k.jsonl

  python mining/generate_rollouts.py \
    --model_path Qwen/Qwen3-4B \
    --dataset rasbt/math_full_minus_math500 \
    --split train \
    --k 4 \
    --output rollouts_math.jsonl \
    --use_gpt_verifier \
    --verifier_base_url http://localhost:8000/v1
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import sys
from pathlib import Path


def get_free_port() -> int:
    """Bind to port 0 so the OS assigns a free port; return it."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return s.getsockname()[1]

# Avoid FlashInfer JIT build (curand.h missing on some CUDA installs); use PyTorch sampler
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

# Add project root for evaluation imports if needed
_project_root = Path(__file__).resolve().parents[1]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import datasets
from transformers import AutoTokenizer
from transformers.tokenization_utils_base import PreTrainedTokenizerBase


# --- Tokenizer / vLLM compatibility (from evaluation scripts) ---
def _all_special_tokens_extended(self):
    tokens = set(self.all_special_tokens)
    tokens.update(getattr(self, "added_tokens_encoder", {}).keys())
    return list(tokens)


def _ensure_all_special_tokens_extended(cls):
    if not hasattr(cls, "all_special_tokens_extended"):
        cls.all_special_tokens_extended = property(_all_special_tokens_extended)


_ensure_all_special_tokens_extended(PreTrainedTokenizerBase)
try:
    from transformers.models.qwen2 import Qwen2Tokenizer
    _ensure_all_special_tokens_extended(Qwen2Tokenizer)
except Exception:
    pass


def _patch_olmo2_config_rope_theta():
    try:
        from transformers.models.olmo2 import Olmo2Config
        if not isinstance(getattr(Olmo2Config, "rope_theta", None), property):
            def _rope_theta(self):
                if "rope_theta" in self.__dict__:
                    return self.__dict__["rope_theta"]
                rp = getattr(self, "rope_parameters", None)
                if rp is not None and isinstance(rp, dict) and "rope_theta" in rp:
                    return rp["rope_theta"]
                return 500000
            Olmo2Config.rope_theta = property(_rope_theta)
    except Exception:
        pass


_patch_olmo2_config_rope_theta()

# Workaround for vLLM + tqdm/huggingface_hub: DisabledTqdm passes disable=True explicitly
# while the caller may already pass disable in kwargs -> "multiple values for keyword argument 'disable'"
try:
    import vllm.model_executor.model_loader.weight_utils as _vllm_wu
    from tqdm.auto import tqdm as _tqdm_base

    def _disabled_tqdm_init(self, *args, **kwargs):
        kwargs["disable"] = True
        _tqdm_base.__init__(self, *args, **kwargs)

    _vllm_wu.DisabledTqdm.__init__ = _disabled_tqdm_init
except Exception:
    pass

from vllm import LLM, SamplingParams


# --- Prompt formatting (from evaluation) ---
def format_messages_as_prompt(tokenizer, messages, add_generation_prompt=True):
    if getattr(tokenizer, "chat_template", None) not in (None, ""):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt
        )
    parts = []
    for m in messages:
        role, content = m.get("role", ""), m.get("content", "")
        if role == "user":
            parts.append(f"User: {content}")
        elif role == "assistant":
            parts.append(f"Assistant: {content}")
        else:
            parts.append(content)
    prompt = "\n\n".join(parts) + ("\n\nAssistant:" if add_generation_prompt else "")
    return prompt


# --- Answer extraction (shared) ---
# Multiple boxed patterns: \boxed{...}, $\boxed{...}$, \(\boxed{...}\); take last by position.
_BOXED_PATTERNS = [
    r"\\boxed\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}",  # \boxed{...} or \boxed{ $12.00 }
    r"\$\s*\\boxed\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}\s*\$",  # $\boxed{...}$
    r"\(\s*\\boxed\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}\s*\)",  # \(\boxed{...}\)
]


def extract_last_boxed(text):
    if not text:
        return None
    last_match = None
    last_end = -1
    for pattern in _BOXED_PATTERNS:
        for m in re.finditer(pattern, text):
            if m.end() > last_end:
                last_end = m.end()
                last_match = m.group(1)
    return last_match


def extract_last_final_answer(text):
    if not text:
        return None
    # Capture to newline or end of string; case-insensitive; optional colon
    patterns = [
        r"(?i)Final\s+Answer\s*:?\s*([^\n]*)",
        r"(?i)The\s+answer\s+is\s*:?\s*([^\n]*)",
        r"(?i)Therefore,?\s*(?:the\s+)?(?:final\s+)?answer\s+is\s*:?\s*([^\n]*)",
        # MMLU-style: "Answer: D" or "Answer is D" (single letter)
        r"(?i)Answer\s*:\s*\$?([A-Da-d])\$?\s*(?:\.|$|\n)",
        r"(?i)Answer\s+is\s+([A-Da-d])\s*(?:\.|$|\n)",
        r"(?i)Answer\s*:\s*\$?([A-Da-d])\$?",
        r"(?i)Answer\s+is\s+([A-Da-d])",
    ]
    last_match = None
    last_end = -1
    for pattern in patterns:
        for m in re.finditer(pattern, text):
            if m.end() > last_end:
                last_end = m.end()
                last_match = m.group(1)
    if last_match is None:
        return None
    last_match = last_match.strip()
    # If the line contains \boxed{...}, extract that value
    if "boxed" in last_match:
        inner = extract_last_boxed(last_match)
        if inner is not None:
            return inner
    return last_match


def extract_solution_from_output(solution_str):
    if solution_str is None or (isinstance(solution_str, str) and solution_str.strip() == ""):
        return None
    if "<|im_start|>user" in solution_str:
        model_output = re.sub(
            r"^.*?<\|im_start\|>assistant",
            "<|im_start|>assistant",
            solution_str,
            flags=re.DOTALL,
            count=1,
        )
    elif "Assistant:" in solution_str:
        model_output = solution_str.split("Assistant:")[-1].strip()
    else:
        model_output = solution_str
    for stop in ["</s>", "<|im_end|>", "<|endoftext|>"]:
        if stop in model_output:
            model_output = model_output.split(stop)[0].strip()
    boxed = extract_last_boxed(model_output)
    if boxed:
        return boxed
    return extract_last_final_answer(model_output)


def strip_latex(response: str) -> str:
    if response is None:
        return ""
    response = response.strip()
    # Remove outer $ ... $ (display math)
    if response.startswith("$") and response.endswith("$"):
        response = response[1:-1].strip()
    # Extract content from \boxed{...} or boxed{...}
    if "boxed{" in response and response.endswith("}"):
        response = response[:-1].split("boxed{")[-1].strip()
    if "text{" in response and response.endswith("}"):
        response = response[:-1].split("text{")[-1].strip()
    if "texttt{" in response and response.endswith("}"):
        response = response[:-1].split("texttt{")[-1].strip()
    # MATH: \text{, and } or \text{ and } -> ", " so "6, 8\text{, and }10" -> "6, 8, 10"
    response = re.sub(r"\\text\{\s*,\s*and\s*\}"," , ", response, flags=re.IGNORECASE)
    response = re.sub(r"\\text\{\s*and\s*\}"," , ", response, flags=re.IGNORECASE)
    response = re.sub(r"\\text\{[^}]*\}", " ", response)
    # \mbox{...} same
    response = re.sub(r"\\mbox\{[^}]*\}", " ", response)
    # Currency: \$ and $ so that \$12.00 / $12.00 -> 12.00 for numeric comparison
    response = response.replace("\\$", "").replace("$", "").strip()
    # Collapse multiple spaces
    response = re.sub(r"\s+", " ", response).strip()
    return response


def _parse_latex_fraction(s: str) -> float | None:
    """Parse \\frac{a}{b} or \\dfrac{a}{b} to float; returns None if not a simple fraction."""
    if not s or "frac" not in s:
        return None
    m = re.search(r"\\dfrac?\s*\{([^{}]+)\}\s*\{([^{}]+)\}", s)
    if not m:
        m = re.search(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", s)
    if not m:
        return None
    try:
        num, den = float(m.group(1).strip()), float(m.group(2).strip())
        return num / den if den != 0 else None
    except (ValueError, ZeroDivisionError):
        return None


def normalize_gsm8k_answer(sample: str) -> str:
    if sample is None:
        sample = ""
    for prefix in [
        "The answer is: ", "The answer is ", "the answer is: ", "the answer is ",
        "The final answer is ", "The final answer is: ", "the final answer is: ", "the final answer is ",
    ]:
        if prefix in sample:
            sample = sample.split(prefix)[-1].strip()
    if sample.endswith("."):
        sample = sample[:-1]
    # Strip trailing "dollars" / "dollar" (e.g. "40 dollars")
    sample = re.sub(r"\s*dollars?\s*$", "", sample, flags=re.IGNORECASE)
    sample = strip_latex(sample)
    # MATH: strip outer parentheses e.g. "(15)" -> "15", "(-15)" -> "-15"
    sample = sample.strip()
    if sample.startswith("(") and sample.endswith(")"):
        inner = sample[1:-1].strip()
        if "(" not in inner or inner.find(")") > inner.find("("):
            sample = inner
    # Keep commas for MATH list answers (e.g. "6, 8, 10"); only remove spaces
    return sample.replace(" ", "").lower()


def _normalize_comma_list(s: str) -> str:
    """Normalize comma-separated list to sorted, no spaces: '8, 6, 10' -> '6,8,10'."""
    parts = [p.strip() for p in s.split(",") if p.strip()]

    def _sort_key(p: str):
        try:
            return (0, float(p))
        except ValueError:
            return (1, p)

    parts = sorted(parts, key=_sort_key)
    return ",".join(parts)


def fuzzy_match_gsm8k(pred: str, ref: str) -> bool:
    pred = normalize_gsm8k_answer(pred) if pred else ""
    ref = normalize_gsm8k_answer(ref) if ref else ""
    if pred == ref:
        return True
    # MATH: comma-separated lists compare as sets (order-independent)
    if "," in pred and "," in ref:
        if _normalize_comma_list(pred) == _normalize_comma_list(ref):
            return True
    # Numeric comparison (handles 12 vs 12.0, etc.)
    try:
        if float(pred) == float(ref):
            return True
    except ValueError:
        pass
    # MATH: \frac{4}{5} vs 0.8 - parse LaTeX fraction and compare to number
    pred_frac = _parse_latex_fraction(pred)
    ref_frac = _parse_latex_fraction(ref)
    if pred_frac is not None and ref_frac is not None:
        if abs(pred_frac - ref_frac) < 1e-9:
            return True
    try:
        if pred_frac is not None and float(ref) == pred_frac:
            return True
        if ref_frac is not None and float(pred) == ref_frac:
            return True
    except ValueError:
        pass
    # MATH: "3 or 5" when ref is "5" - ref is one of the alternatives (single-value ref only)
    if "," not in ref and ("or" in pred or "and" in pred):
        alternatives = [p.strip() for p in re.split(r"or|and", pred) if p.strip()]
        if ref in alternatives:
            return True
    return False


# MMLU: patterns for option letter (last occurrence wins)
_MMLU_LETTER_PATTERNS = [
    r"\\boxed\s*\{([A-Da-d])\}",  # \boxed{B}
    r"\$\s*\\boxed\s*\{([A-Da-d])\}\s*\$",
    r"(?i)Answer\s*:\s*\$?([A-D])\$?",
    r"(?i)Answer\s+is\s+([A-D])",
    r"(?i)The\s+answer\s+is\s*:?\s*\$?([A-D])\$?",
    r"(?i)Final\s+Answer\s*:?\s*\$?([A-D])\$?",
    r"(?i)option\s*[\(\s]*([A-D])[\)\s]*\.?",  # option B / Option (B)
]


def get_mmlu_prediction(output: str) -> str | None:
    solution = extract_solution_from_output(output)
    if solution:
        for option in ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]:
            if option in solution.upper():
                return option
    # Fallback: scan raw output for last MMLU-style letter
    if not output:
        return None
    last_letter = None
    last_end = -1
    for pattern in _MMLU_LETTER_PATTERNS:
        for m in re.finditer(pattern, output):
            if m.end() > last_end:
                last_end = m.end()
                last_letter = m.group(1).upper()
    return last_letter


# --- Dataset configs ---
GSM8K_QUERY_SUFFIX = (
    "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
)
# Exact prompt used by verl's GSM8K preprocessing (data/gsm8k/*.parquet), for models trained with GRPO on it.
VERL_GSM8K_SUFFIX = " Let's think step by step and output the final answer after \"####\"."
MATH_QUERY_SUFFIX = (
    "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
)
MMLU_QUERY_SUFFIX = (
    "\n\nPlease reason step by step, and put your final answer option within \\boxed{}. "
    "Only put the option letter in the box, e.g. \\boxed{A}. There is only one correct answer."
)


def form_options(options: list) -> str:
    opts = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
    lines = ["Options are:"]
    for o, letter in zip(options, opts):
        lines.append(f"({letter}): {o}")
    return "\n".join(lines)


def load_and_format_gsm8k(dataset_name: str, config: str | None, split: str, max_samples: int | None):
    kwargs = {"path": dataset_name, "split": split}
    if config:
        kwargs["name"] = config
    ds = datasets.load_dataset(**kwargs)
    examples = list(ds)
    if max_samples is not None and max_samples < len(examples):
        import random
        rng = random.Random(42)
        examples = rng.sample(examples, max_samples)
    formatted = []
    for ex in examples:
        question = ex["question"]
        answer_full = ex["answer"]
        # Ground truth is the part after "#### "
        if "#### " in answer_full:
            gt = answer_full.split("#### ")[-1].strip()
        else:
            gt = answer_full.strip()
        prompt_content = question + GSM8K_QUERY_SUFFIX
        formatted.append({
            "input": {"question": question, "answer": answer_full, "ground_truth": gt},
            "prompt_content": prompt_content,
            "dataset": dataset_name,
            "verify": ("gsm8k", gt),
        })
    return formatted


def load_and_format_mmlu(dataset_name: str, config: str | None, split: str, max_samples: int | None):
    # cais/mmlu has no "train" split; valid: test, validation, dev, auxiliary_train
    if split == "train":
        split = "auxiliary_train"
    kwargs = {"path": dataset_name, "split": split}
    if config:
        kwargs["name"] = config
    ds = datasets.load_dataset(**kwargs)
    examples = list(ds)
    if max_samples is not None and max_samples < len(examples):
        import random
        rng = random.Random(42)
        examples = rng.sample(examples, max_samples)
    formatted = []
    for ex in examples:
        question = ex["question"]
        choices = ex.get("choices", ex.get("options", []))
        answer = ex["answer"]
        if isinstance(answer, int):
            gt = chr(ord("A") + answer) if 0 <= answer <= 25 else str(answer)
        else:
            gt = str(answer).strip().upper()
        options_str = form_options(choices)
        prompt_content = question + "\n" + options_str + MMLU_QUERY_SUFFIX
        formatted.append({
            "input": {"question": question, "choices": choices, "answer": ex["answer"], "ground_truth": gt},
            "prompt_content": prompt_content,
            "dataset": dataset_name,
            "verify": ("mmlu", gt),
        })
    return formatted


def load_and_format_math500(dataset_name: str, split: str, max_samples: int | None):
    """HuggingFaceH4/math-500 (cached): problem, answer. Same prompt suffix and verification as MATH."""
    ds = datasets.load_dataset(dataset_name, split=split or "test")
    examples = list(ds)
    if max_samples is not None and max_samples < len(examples):
        import random
        examples = random.Random(42).sample(examples, max_samples)
    return [{"input": {"problem": ex["problem"], "answer": ex["answer"], "ground_truth": ex["answer"]},
             "prompt_content": ex["problem"] + MATH_QUERY_SUFFIX, "dataset": dataset_name, "verify": ("math", ex["answer"])} for ex in examples]


def load_and_format_math_full_minus_math500(
    dataset_name: str, config: str | None, split: str, max_samples: int | None
):
    """Load rasbt/math_full_minus_math500: problem, solution, answer, unique_id."""
    kwargs = {"path": dataset_name, "split": split}
    if config:
        kwargs["name"] = config
    ds = datasets.load_dataset(**kwargs)
    examples = list(ds)
    if max_samples is not None and max_samples < len(examples):
        import random
        rng = random.Random(42)
        examples = rng.sample(examples, max_samples)
    formatted = []
    for ex in examples:
        problem = ex["problem"]
        answer = ex.get("answer", ex.get("solution", ""))
        if isinstance(answer, str) and answer.strip():
            gt = answer.strip()
        else:
            gt = str(answer).strip()
        prompt_content = problem + MATH_QUERY_SUFFIX
        formatted.append({
            "input": {"problem": problem, "answer": gt, "unique_id": ex.get("unique_id")},
            "prompt_content": prompt_content,
            "dataset": dataset_name,
            "verify": ("math", gt),
        })
    return formatted


def load_and_format_rlvr(
    dataset_name: str, config: str | None, split: str, max_samples: int | None
):
    """Load allenai/RLVR-GSM-MATH-IF-Mixed-Constraints: messages, ground_truth, constraint, etc."""
    kwargs = {"path": dataset_name, "split": split}
    if config:
        kwargs["name"] = config
    ds = datasets.load_dataset(**kwargs)
    examples = list(ds)
    if max_samples is not None and max_samples < len(examples):
        import random
        rng = random.Random(42)
        examples = rng.sample(examples, max_samples)
    formatted = []
    for ex in examples:
        messages = ex["messages"]
        ground_truth = (ex.get("ground_truth") or "").strip()
        formatted.append({
            "input": {
                "messages": messages,
                "ground_truth": ground_truth,
                "constraint": ex.get("constraint"),
                "constraint_type": ex.get("constraint_type"),
                "dataset_field": ex.get("dataset"),
            },
            "messages": messages,
            "prompt_content": None,
            "dataset": dataset_name,
            "verify": ("rlvr_math", ground_truth),
        })
    return formatted


# --- verl parquet datasets (the RL data itself): raw prompt exactly as verl fed it, scored with verl's reward ---
_VERL_REWARD_DIR = Path(__file__).resolve().parents[1] / "verl" / "utils" / "reward_score"
_VERL_REWARD_MODULES = {}


def _verl_reward_module(name: str):
    """Import verl/utils/reward_score/<name>.py standalone (the verl package itself needs tensordict etc.)."""
    if name not in _VERL_REWARD_MODULES:
        import importlib.util
        spec = importlib.util.spec_from_file_location(f"verl_reward_{name}", _VERL_REWARD_DIR / f"{name}.py")
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        _VERL_REWARD_MODULES[name] = mod
    return _VERL_REWARD_MODULES[name]


_VERL_SOURCE_MODULE = {"openai/gsm8k": "gsm8k", "triviaqa": "search_r1_like_qa_em", "hotpotqa": "search_r1_like_qa_em",
                       "mmlu": "mmlu", "social_iqa": "social_iqa"}


def verl_reward_score(text: str, data_source: str, ground_truth) -> bool:
    """Same dispatch as verl.utils.reward_score.default_compute_score for the multi-task mixture."""
    mod = _verl_reward_module(_VERL_SOURCE_MODULE[data_source])
    res = mod.compute_score(text, ground_truth)
    if isinstance(res, dict):
        res = res.get("score", 0.0)
    return float(res) >= 1.0


def _to_builtin(x):
    if hasattr(x, "tolist"):
        return x.tolist()
    if isinstance(x, dict):
        return {k: _to_builtin(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_builtin(v) for v in x]
    return x


def load_and_format_verl_parquet(path: str, max_samples: int | None):
    import pandas as pd
    df = pd.read_parquet(path)
    rows = df.to_dict("records")
    if max_samples is not None and max_samples < len(rows):
        import random
        rows = random.Random(42).sample(rows, max_samples)
    formatted = []
    for r in rows:
        msgs = _to_builtin(r["prompt"])
        content = msgs[0]["content"] if isinstance(msgs, list) else str(msgs)
        gt = _to_builtin(r["reward_model"])["ground_truth"]
        formatted.append({
            "input": {"question": content, "ground_truth": gt, "data_source": r["data_source"]},
            "prompt_content": None,
            "raw_prompt": content,          # verl feeds the message content verbatim (no chat template for these base models)
            "dataset": path,
            "verify": ("verl", (r["data_source"], gt)),
        })
    return formatted


def load_dataset_examples(dataset_name: str, config: str | None, split: str, max_samples: int | None):
    name_lower = dataset_name.lower()
    if name_lower.endswith(".parquet"):
        return load_and_format_verl_parquet(dataset_name, max_samples)
    if "gsm8k" in name_lower or dataset_name == "openai/gsm8k":
        return load_and_format_gsm8k(dataset_name, config or "main", split, max_samples)
    if "mmlu" in name_lower or "cais/mmlu" in dataset_name:
        # cais/mmlu requires a config (e.g. subject or 'all'); default to 'all' if not set
        return load_and_format_mmlu(dataset_name, config or "all", split, max_samples)
    if "math_full_minus_math500" in dataset_name or dataset_name == "rasbt/math_full_minus_math500":
        return load_and_format_math_full_minus_math500(dataset_name, config, split, max_samples)
    if "math-500" in name_lower:
        return load_and_format_math500(dataset_name, split, max_samples)
    if "rlvr" in name_lower or "RLVR-GSM-MATH-IF" in dataset_name or dataset_name == "allenai/RLVR-GSM-MATH-IF-Mixed-Constraints":
        return load_and_format_rlvr(dataset_name, config, split, max_samples)
    raise ValueError(
        "Unknown dataset: {!r}. Supported: openai/gsm8k, cais/mmlu, rasbt/math_full_minus_math500, allenai/RLVR-GSM-MATH-IF-Mixed-Constraints.".format(
            dataset_name
        )
    )


def verl_gsm8k_score(text: str, ground_truth: str) -> bool:
    """Identical to verl.utils.reward_score.gsm8k.compute_score(method='strict'): the last '#### N' within the
    final 300 characters, commas and '$' removed, compared as a string to the ground truth."""
    if len(text) > 300:
        text = text[-300:]
    sols = re.findall(r"#### (\-?[0-9\.\,]+)", text)
    if not sols:
        return False
    return sols[-1].replace(",", "").replace("$", "") == str(ground_truth).strip()


SCORER = "default"


def verify_rollout(
    text: str,
    kind: str,
    ground_truth: str,
    verifier_sampler=None,
) -> bool:
    """Verify a single rollout. For math/gsm8k, optionally use GPT-based verifier (check_equality)."""
    if kind == "verl":
        data_source, gt = ground_truth
        return verl_reward_score(text, data_source, gt)
    if kind == "gsm8k" and SCORER == "verl_gsm8k":
        return verl_gsm8k_score(text, ground_truth)
    if kind == "gsm8k":
        hashes = re.findall(r"#### (\-?[0-9\.\,]+)", text)  # verl-style final answer
        if hashes:
            return fuzzy_match_gsm8k(hashes[-1].strip().rstrip("."), ground_truth)
        extracted = extract_solution_from_output(text)
        if verifier_sampler is not None:
            return _check_equality_with_sampler(verifier_sampler, extracted or "", ground_truth)
        return fuzzy_match_gsm8k(extracted or "", ground_truth)
    if kind == "math":
        extracted = extract_solution_from_output(text)
        if verifier_sampler is not None:
            return _check_equality_with_sampler(verifier_sampler, extracted or "", ground_truth)
        return fuzzy_match_gsm8k(extracted or "", ground_truth)
    if kind == "rlvr_math":
        extracted = extract_solution_from_output(text)
        if verifier_sampler is not None:
            return _check_equality_with_sampler(verifier_sampler, extracted or "", ground_truth)
        return fuzzy_match_gsm8k(extracted or "", ground_truth)
    if kind == "mmlu":
        pred = get_mmlu_prediction(text)
        return pred is not None and pred.upper() == ground_truth.upper()
    return False


# Same as evaluation/simple-evals/common.py EQUALITY_TEMPLATE + check_equality
_EQUALITY_TEMPLATE = r"""
Look at the following two expressions (answers to a math problem) and judge whether they are equivalent. Only perform trivial simplifications

Examples:

    Expression 1: $2x+3$
    Expression 2: $3+2x$

Yes

    Expression 1: 3/2
    Expression 2: 1.5

Yes

    Expression 1: $x^2+2x+1$
    Expression 2: $y^2+2y+1$

No

    Expression 1: $x^2+2x+1$
    Expression 2: $(x+1)^2$

Yes

    Expression 1: 3245/5
    Expression 2: 649

No
(these are actually equal, don't mark them equivalent if you need to do nontrivial simplifications)

    Expression 1: 2/(-3)
    Expression 2: -2/3

Yes
(trivial simplifications are allowed)

    Expression 1: 72 degrees
    Expression 2: 72

Yes
(give benefit of the doubt to units)

    Expression 1: 64
    Expression 2: 64 square feet

Yes
(give benefit of the doubt to units)

---

YOUR TASK


Respond with only "Yes" or "No" (without quotes). Do not include a rationale.

    Expression 1: %(expression1)s
    Expression 2: %(expression2)s
""".strip()


def _check_equality_with_sampler(sampler, expr1: str, expr2: str) -> bool:
    """Use GPT-based verifier (same logic as evaluation/simple-evals common.check_equality)."""
    prompt = _EQUALITY_TEMPLATE % {"expression1": expr1 or "", "expression2": expr2 or ""}
    response = sampler([{"role": "user", "content": prompt}])
    return (response or "").lower().strip() == "yes"


class _VerifierSampler:
    """OpenAI-compatible API sampler for GPT-based verification (Yes/No equivalence check)."""

    def __init__(self, base_url: str, model: str, max_tokens: int = 32):
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key="EMPTY")
        self.model = model
        self.max_tokens = max_tokens

    def __call__(self, message_list: list) -> str:
        messages = [{"role": m.get("role", "user"), "content": m.get("content", "")} for m in message_list]
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.0,
            max_tokens=self.max_tokens,
        )
        return (response.choices[0].message.content or "").strip()


def main():
    parser = argparse.ArgumentParser(
        description="Generate k rollouts per input, verify correctness, write JSONL."
    )
    parser.add_argument("--model_path", type=str, required=True, help="Path or HF id of the model")
    parser.add_argument("--dataset", type=str, required=True, help="e.g. openai/gsm8k or cais/mmlu")
    parser.add_argument("--config", type=str, default=None, help="Dataset config (e.g. main for gsm8k)")
    parser.add_argument("--split", type=str, default="train", help="Dataset split (train, test, auxiliary_train, etc.)")
    parser.add_argument("--k", type=int, required=True, help="Number of rollouts per input")
    parser.add_argument("--output", type=str, required=True, help="Output JSONL path")
    parser.add_argument("--max_samples", type=int, default=None, help="Cap number of inputs (default: all)")
    parser.add_argument("--scorer", type=str, default="default", choices=["default", "verl_gsm8k"],
                        help="verl_gsm8k: score exactly like verl's GSM8K RL reward (strict '#### N' match)")
    parser.add_argument("--prompt_style", type=str, default="chat", choices=["chat", "verl_gsm8k"],
                        help="chat: user message through the chat template (or User:/Assistant: fallback); "
                             "verl_gsm8k: raw question + verl's GSM8K instruction, no role markers (for models RL-trained with verl on GSM8K)")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature for diversity")
    parser.add_argument("--max_tokens", type=int, default=4096, help="Max new tokens per rollout")
    parser.add_argument("--tensor_parallel_size", type=int, default=1, help="vLLM tensor parallel GPUs")
    parser.add_argument(
        "--use_gpt_verifier",
        action="store_true",
        help="Use GPT-based verifier for math answers (requires OpenAI-compatible API server, e.g. vLLM).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Port for vLLM/verifier API (default: auto-detect a free port).",
    )
    parser.add_argument(
        "--verifier_base_url",
        type=str,
        default=None,
        help="Base URL for verifier API (default: http://localhost:<port>/v1 with --port or a free port).",
    )
    parser.add_argument(
        "--verifier_model",
        type=str,
        default=None,
        help="Model name for verifier API (default: same as --model_path).",
    )
    parser.add_argument(
        "--local_files_only",
        action="store_true",
        help="Load tokenizer/model from local files only (no Hugging Face Hub). Use when running on nodes without outbound internet.",
    )
    args = parser.parse_args()

    # Resolve port and verifier base URL (use free port if not specified)
    vllm_port = args.port if args.port is not None else get_free_port()
    if args.verifier_base_url is None:
        args.verifier_base_url = f"http://localhost:{vllm_port}/v1"
    if args.port is None:
        print(f"Using vLLM/verifier port: {vllm_port} (auto-detected free port)")

    # Auto-detect local path: avoid HF Hub API calls when model is on disk (e.g. cluster nodes without network)
    use_local = args.local_files_only or Path(args.model_path).expanduser().resolve().is_dir()

    verifier_sampler = None
    if args.use_gpt_verifier:
        verifier_model = args.verifier_model or args.model_path
        verifier_sampler = _VerifierSampler(args.verifier_base_url, verifier_model)
        print(f"Using GPT verifier at {args.verifier_base_url} with model {verifier_model}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=use_local)
    llm = LLM(model=args.model_path, tensor_parallel_size=args.tensor_parallel_size)

    examples = load_dataset_examples(
        args.dataset, args.config, args.split, args.max_samples
    )
    if not examples:
        print("No examples loaded.", file=sys.stderr)
        return

    # Build prompts: each input repeated k times for k rollouts
    # RLVR uses preformatted messages; other datasets use prompt_content (single user message).
    global SCORER
    SCORER = args.scorer
    prompts = []
    for ex in examples:
        if args.prompt_style == "verl_gsm8k" and ex.get("verify", ("",))[0] == "gsm8k":
            prompt_str = ex["input"]["question"] + VERL_GSM8K_SUFFIX
        elif ex.get("raw_prompt") is not None:
            prompt_str = ex["raw_prompt"]
        elif ex.get("prompt_content") is not None:
            prompt_str = format_messages_as_prompt(
                tokenizer, [{"role": "user", "content": ex["prompt_content"]}], add_generation_prompt=True
            )
        else:
            prompt_str = format_messages_as_prompt(tokenizer, ex["messages"], add_generation_prompt=True)
        for _ in range(args.k):
            prompts.append(prompt_str)

    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=1.0,
        max_tokens=args.max_tokens,
    )
    outputs = llm.generate(prompts, sampling_params)

    # Map each output to (example_index, rollout_index)
    out_idx = 0
    with open(args.output, "w") as out_file:
        for i, ex in enumerate(examples):
            rollouts = []
            for j in range(args.k):
                text = outputs[out_idx].outputs[0].text
                kind, gt = ex["verify"]
                correct = verify_rollout(text, kind, gt, verifier_sampler=verifier_sampler)
                rollouts.append({"text": text, "correct": correct})
                out_idx += 1

            record = {
                "dataset": ex["dataset"],
                "input": ex["input"],
                "rollouts": rollouts,
            }
            out_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            if (i + 1) % 10 == 0 or (i + 1) == len(examples):
                print(f"Wrote {i + 1}/{len(examples)} records to {args.output}")

    print("Done.")


if __name__ == "__main__":
    main()
