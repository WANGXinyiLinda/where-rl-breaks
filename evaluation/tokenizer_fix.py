"""
Apply tokenizer compatibility fix for vLLM before vLLM is imported.

Qwen2Tokenizer (used by Qwen3 checkpoints) may not define all_special_tokens_extended;
vLLM's get_cached_tokenizer expects it. This module patches the tokenizer base class
so vLLM serve and in-process LLM both work with Qwen2/Qwen3 tokenizers.
"""
from transformers.tokenization_utils_base import PreTrainedTokenizerBase


def _all_special_tokens_extended(self):
    tokens = set(self.all_special_tokens)
    tokens.update(getattr(self, "added_tokens_encoder", {}).keys())
    return list(tokens)


def _ensure_all_special_tokens_extended(cls):
    if not hasattr(cls, "all_special_tokens_extended"):
        cls.all_special_tokens_extended = property(_all_special_tokens_extended)


def apply_tokenizer_fix():
    _ensure_all_special_tokens_extended(PreTrainedTokenizerBase)
    try:
        from transformers.models.qwen2 import Qwen2Tokenizer
        _ensure_all_special_tokens_extended(Qwen2Tokenizer)
    except Exception:
        pass


# Apply when module is imported so any later vLLM import sees the fix.
apply_tokenizer_fix()
