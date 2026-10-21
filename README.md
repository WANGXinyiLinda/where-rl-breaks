# Where RL Breaks: Localizing and Repairing Failures via Targeted Continued Pretraining

Code for the paper *Where RL Breaks: Localizing and Repairing Failures via Targeted Continued
Pretraining* ([arXiv](https://arxiv.org/abs/2610.25836)). When RL with verifiable rewards
fails, the failures are localized: a small set of *n*-grams in the policy's own rollouts predicts
which rollouts fail. We use those failure *n*-grams as exact-match queries into the pretraining
corpus, retrieve about 35M tokens, and continue pretraining the base model on them before RL, which
beats the same amount of random pretraining text in 10 of 11 settings. The repository is
[verl](https://github.com/volcengine/verl) (commit `214d0f0a`) plus the paper's mining, retrieval,
continued-pretraining, RL and evaluation code; see the verl repository for verl itself.

![Overview: failure n-grams are mined from RL rollouts, text containing them is retrieved from the pretraining corpus, the base model is continued-pretrained on it, and the same RL recipe is re-run.](assets/figure1.png)

*Figure 1 of the paper. We mine failure n-grams from RL rollouts, retrieve text containing them, continue pretraining on it, and re-run the same RL recipe. The resulting policy consistently outperforms training on an equal amount of text sampled from the same corpora.*

## Install

```bash
git clone https://github.com/WANGXinyiLinda/where-rl-breaks.git && cd where-rl-breaks
pip install -e .
pip install -r requirements.txt
```

Tested inside the verl Docker image `verlai/verl:app-verl0.5-transformers4.55.4-vllm0.10.0-mcore0.13.0-te2.2`
(PyTorch, transformers 4.55.4 and vLLM 0.10.0 come from the image).

## Quickstart

`./run.sh` is the only entry point: it uses `sbatch` when available (`RUN=bash` forces local runs,
`SBATCH_ARGS="--partition=..."` adds cluster flags) and writes everything below the repository.
The worked example of the paper, OLMo2-1B on GSM8K with a self-mined 35M-token corpus:

```bash
./run.sh data gsm8k                                               # datasets/gsm8k/{train,test}.parquet
./run.sh rl allenai/OLMo-2-0425-1B gsm8k                          # checkpoints/gsm8k/OLMo-2-0425-1B_grpo_gsm8k/{rollout_data,validation_data}
./run.sh mine checkpoints/gsm8k/OLMo-2-0425-1B_grpo_gsm8k         # .../patterns_n5-5_step*.json and .../queries.txt
INFINI_GRAM_INDEX_DIR=/path/to/indexes ./run.sh retrieve checkpoints/gsm8k/OLMo-2-0425-1B_grpo_gsm8k/queries.txt gsm8k_failure   # infini-gram-outputs/gsm8k_failure/
./run.sh cpt gsm8k_failure allenai/OLMo-2-0425-1B                 # checkpoints/gsm8k_failure/OLMo-2-0425-1B_pretrain_35000000/global_step_16/huggingface
./run.sh rl checkpoints/gsm8k_failure/OLMo-2-0425-1B_pretrain_35000000/global_step_16/huggingface gsm8k   # checkpoints/gsm8k/OLMo-2-0425-1B_pretrain_35000000_grpo_gsm8k/
```

`./run.sh example` submits the whole chain with job dependencies (`--dry-run` prints the commands).
Greedy test accuracy of a run is the mean `score` in `validation_data/<last step>.jsonl`; the
retrieval step needs local [infini-gram](https://infini-gram.io) indexes of Dolmino-mix and OLMoE-mix.
`./run.sh` with no arguments lists every subcommand (`data`, `rl`, `mine`, `retrieve`, `cpt`, `eval`, `example`).

## Layout

- `run.sh` driver; `scripts/env.sh` the environment variables (all defaults inside the repo)
- `mining/` n-gram mining, retrieval, corpus construction and pass@k scoring
- `scripts/` SLURM job scripts: `train_rl/`, `cpt/`, `retrieval/`, `eval/`, `analysis/`, `mining/`, `experiments/`
- `data_preprocess/` builds the RL parquet files; `data/` the paper's query lists and analysis artifacts
- `evaluation/` benchmark suite (simple-evals based) and vLLM serving
- `stage1/` OLMo configs, scripts and patch for inserting the repair after pretraining stage 1
- `verl/` verl with the paper's changes (pretrain-mode SFT trainer, reward functions, verifier worker, rollout dumps)

No retrieved corpora and no checkpoints are released; the corpora are rebuilt from the public
pretraining corpora with the retrieval scripts and the query lists in `data/queries/`. Base models
are the public Hugging Face releases (OLMo2, Qwen3), including allenai's stage-1 OLMo2-1B checkpoint.

## Citation

```bibtex
@article{wang2026rlbreaks,
  title={Where RL Breaks: Localizing and Repairing Failures via Targeted Continued Pretraining},
  author={Wang, Xinyi and Chen, Danqi},
  journal={arXiv preprint arXiv:2610.25836},
  year={2026},
  url={https://arxiv.org/abs/2610.25836}
}
```

## License

Apache License 2.0 ([LICENSE](LICENSE), [Notice.txt](Notice.txt); verl is Copyright 2023-2024
Bytedance Ltd.). `evaluation/simple-evals` is derived from
[openai/simple-evals](https://github.com/openai/simple-evals), MIT License.

[AGENTS.md](AGENTS.md) holds the full map: every script, environment variable, cluster and offline
notes, per-stage knobs, and the index from the paper's experiments to the scripts that run them.
