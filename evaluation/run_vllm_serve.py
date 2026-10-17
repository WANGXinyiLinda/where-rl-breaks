#!/usr/bin/env python3
"""
Run vLLM serve with tokenizer and model-config compatibility fixes applied first.

- Tokenizer: Qwen2/Qwen3 tokenizers that lack all_special_tokens_extended.
- OLMo-2: vLLM expects config.rope_theta but newer transformers Olmo2Config may
  only have rope_parameters; we patch Olmo2Config.rope_theta so vLLM can load OLMo-2.
- Chat template: As of transformers v4.44, a default chat template is no longer allowed.
  If the model tokenizer has no chat_template, we pass a fallback via --chat-template
  so the chat completion API works (e.g. OLMo-2 Base / GRPO checkpoints).

Usage:
  python -m evaluation.run_vllm_serve MODEL_PATH [vllm serve options...]
  e.g. python -m evaluation.run_vllm_serve checkpoints/.../step_45_hf --tensor-parallel-size 1
"""
import os
import sys

# Apply tokenizer fix before vLLM is imported (must run in same process as vllm).
import evaluation.tokenizer_fix  # noqa: F401


def _patch_olmo2_config_rope_theta():
    """Ensure Olmo2Config has rope_theta for vLLM (transformers may only have rope_parameters)."""
    try:
        from transformers.models.olmo2 import Olmo2Config
    except Exception:
        return
    if isinstance(getattr(Olmo2Config, "rope_theta", None), property):
        return
    def _rope_theta(self):
        if "rope_theta" in self.__dict__:
            return self.__dict__["rope_theta"]
        rp = getattr(self, "rope_parameters", None)
        if rp is not None and isinstance(rp, dict) and "rope_theta" in rp:
            return rp["rope_theta"]
        return 500000  # OLMo-2 default
    Olmo2Config.rope_theta = property(_rope_theta)


def _ensure_chat_template_for_vllm(argv_after_serve):
    """
    If the model path is the first arg and its tokenizer has no chat_template,
    return a list of args to append: ["--chat-template", path_to_fallback].
    Otherwise return [].
    """
    if not argv_after_serve:
        return []
    model_path = argv_after_serve[0]
    if model_path.startswith("-"):
        return []
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        if getattr(tokenizer, "chat_template", None) not in (None, ""):
            return []
    except Exception:
        return []
    this_dir = os.path.dirname(os.path.abspath(__file__))
    template_path = os.path.join(this_dir, "chat_templates", "generic_user_assistant.jinja2")
    if not os.path.isfile(template_path):
        return []
    return ["--chat-template", template_path]


_patch_olmo2_config_rope_theta()

# Build vLLM serve argv: "vllm serve MODEL [options...]" and inject --chat-template if needed
argv_after_serve = sys.argv[1:]
extra = _ensure_chat_template_for_vllm(argv_after_serve)
sys.argv = ["vllm", "serve"] + argv_after_serve + extra

from vllm.entrypoints.cli.main import main

if __name__ == "__main__":
    main()
