# Evaluation

Greedy benchmark evaluation of a HuggingFace checkpoint served with vLLM.

* `simple-evals/` is derived from [openai/simple-evals](https://github.com/openai/simple-evals)
  (MIT License, Copyright (c) 2024 OpenAI; see `simple-evals/LICENSE`). We added GSM8K, MATH-500,
  Minerva, OlympiadBench, AMC, AIME 2024/2025 and GPQA tasks that talk to a local vLLM server
  (`sampler/qwen_chat_completion_sampler.py`), a rule-based equality checker (`--checker local`:
  normalized string match plus `math_verify`), and `regrade_html.py`, which re-scores a saved run from
  its HTML report with the rule checker. Every General Reasoner number in the paper is rule-graded.
* `run_vllm_serve.py` starts the vLLM server used by `scripts/eval/simple_eval_param.sh`.

* `chat_templates/generic_user_assistant.jinja2` and `tokenizer_fix.py` give base models without a
  chat template a minimal `user:` / `assistant:` template for the vLLM server.

Typical use (one GPU, offline, results written next to the model):

```bash
./run.sh eval checkpoints/general_reasoner/<run>/global_step_226/actor        # exports the actor, then runs the suite
# or: source scripts/env.sh; MODEL_PATH=<hf dir or Hugging Face id> sbatch scripts/eval/simple_eval_param.sh
```
