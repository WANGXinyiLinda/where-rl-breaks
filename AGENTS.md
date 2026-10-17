# Working in this repository

Notes for coding agents (and humans who want the details the README leaves out).

## Purpose

Code release for *Where RL Breaks: Localizing and Repairing Failures via Targeted Continued
Pretraining* (Wang and Chen, 2026). The pipeline has four stages:

1. **Mine.** Run GRPO with verl; every run dumps its training rollouts. Mine low-accuracy
   *n*-grams ("failure states") from them (`mining/mine_patterns.py`).
2. **Retrieve.** Use the lowest-accuracy spans as exact-match queries into infini-gram indexes of the
   pretraining corpus; each match is a 2000-token window (`mining/search.py`).
3. **Continue pretraining (CPT).** Tokenize the windows to a fixed token budget with an equal budget
   per query, train the base model on them with verl's SFT trainer in pretrain mode
   (`scripts/preprocess_pretrain_tokens.py`, `verl/trainer/fsdp_sft_trainer.py`).
4. **RL and evaluation.** GRPO on the repaired model, greedy test accuracy from the validation
   dumps, the simple-evals suite for General Reasoner models, pass@k curves.

The repository is verl at commit `214d0f0a` (v0.5.0.dev) with the changes listed below. No
retrieved corpora, datasets or checkpoints are committed or released.

## What differs from upstream verl

Modified upstream files (keep edits to verl confined to these):
`verl/trainer/config/{_generated_ppo_trainer,generation,ppo_trainer,sft_trainer}.yaml`,
`verl/trainer/{fsdp_sft_trainer,main_eval,main_generation,main_ppo}.py`, `verl/trainer/ppo/ray_trainer.py`,
`verl/utils/dataset/{__init__,rl_dataset,sft_dataset}.py`, `verl/utils/fs.py`,
`verl/utils/reward_score/__init__.py`, `verl/utils/torch_functional.py`,
`verl/workers/config/model.py`, `verl/workers/engine/fsdp/transformer_impl.py`, `verl/workers/fsdp_workers.py`.
What they add: pretrain mode for the SFT trainer (`data.tokenized_dir`, `PretrainDataset`,
`PretrainTokenizedDataset` in `verl/utils/dataset/pretrain_*.py`), the reward functions
`verl/utils/reward_score/{general_reasoner,mmlu,social_iqa}.py` and data-source routing, the verifier
reward worker `verl/workers/verifier.py` (`reward_model.strategy=verifier`), JSONL dumps of training
rollouts and validation outputs with `data_source`/`data_split` fields and configurable special-token
logging (`trainer.logged_special_tokens`, `trainer.log_val_generations_to_tracking`), base-model
prompting without a chat template, schema normalization when concatenating parquet files with
different `extra_info` structs, `add_special_tokens=True` when tokenizing prompts, `use_reentrant=True`
gradient checkpointing, and paper defaults in `ppo_trainer.yaml` (rollout/validation dump dirs,
4 GPUs, save every 20 steps, validate every 10, keep one checkpoint). Upstream's `.github/`, `recipe/`, `examples/`, `tests/`, `docs/` and `docker/` are not included;
see the verl repository for them.

## Directory map

```
run.sh                      the driver (see below); scripts/env.sh the environment variables
mining/                     mine_patterns.py (n-gram mining; cot_stats.py is its helper module), search.py (infini-gram
                            retrieval), generate_rollouts.py (k rollouts per question with vLLM),
                            rescore_rollouts.py (rule-graded pass@k), filter_windows.py,
                            count_queries.py, sample_random_docs.py, mix_tokenized.py, shards_to_olmo_npy.py,
                            infini_gram_api.py (public infini-gram API)
scripts/train_rl/           one SLURM script per model and setting (GRPO via verl.trainer.main_ppo)
scripts/cpt/                tokenize.sh, pretrain_1B.sh (1 GPU), pretrain_4B.sh (4 GPUs), pretrain_35MT*.sh (hand-picked
                            corpus and its control), pretrain.sh / pretrain_7B.sh (older corpus-directory variants),
                            mix_tokenized.sh (replay mixes), shards_to_olmo.sh (tokenized corpus -> OLMo .npy)
scripts/retrieval/          search.sh, sample_random.sh, filter_windows.sh, count_queries.sh, search_infini_gram.sh
scripts/eval/               merge_hf.sh (FSDP shards -> HF), simple_eval_param.sh (eight-benchmark suite)
scripts/analysis/           mine_queries.sh (mining + query export), generate_passk.sh, rescore_files.sh, regrade.sh
scripts/mining/             example invocations of the mining scripts with the paper's arguments
scripts/experiments/        launch*.sh: the paper's sweeps (seeds, controls, budget, replay, pass@k) as SLURM chains
scripts/preprocess_pretrain_tokens.py   tokenization of retrieved windows into 4096-token sequences
data_preprocess/            gsm8k.py, mmlu.py, qa.py / qa_test.py (TriviaQA), social_iqa.py, general_reasoner.py
data/queries/*.txt          the paper's retrieval query lists; data/counts/*.json document counts; data/*.json
                            failure five-gram sets and failure-state curves (reported in Table 1, Figure 2, Table 3)
evaluation/                 simple-evals fork (MIT), run_vllm_serve.py; see evaluation/README.md
stage1/                     OLMo configs, scripts and olmo.patch for CPT inside OLMo2-1B's pretraining schedule; stage1/README.md
```

Run outputs (all git-ignored): `datasets/`, `models/`, `checkpoints/`, `tokenized/`,
`infini-gram-outputs/`, `logs/`, `img/`.

## run.sh

`./run.sh [--dry-run] <command>`; it sources `scripts/env.sh`, creates `logs/`, and submits each job
with `sbatch` when it exists, else runs it with `bash` (`RUN=bash|sbatch` overrides; `SBATCH_ARGS`
is appended to every sbatch call; `--dry-run` prints the commands). Job logs go to `logs/<job>.log`.

| Command | Calls | Output |
|---|---|---|
| `data <gsm8k\|mmlu\|triviaqa\|social_iqa\|general_reasoner\|all>` | `data_preprocess/*.py` (foreground) | `$DATA_DIR/<set>/*.parquet`; `general_reasoner` also downloads the verifier |
| `rl <model> <dataset> [NAME=..]` | `scripts/train_rl/grpo_<family>.sh <dataset>` (`grpo_qwen_4b.sh` for Qwen3-4B; `grpo_<family>_general_reasoner.sh` for `general_reasoner`) | `checkpoints/<dataset>/<NAME>_grpo_<dataset>/` |
| `mine <run-dir> [step]` | `scripts/analysis/mine_queries.sh` | `<run-dir>/patterns_n5-5_step<N>*.json`, `<run-dir>/queries.txt` |
| `retrieve <queries.txt> <out>` | `scripts/retrieval/search.sh` once per index | `infini-gram-outputs/<out>/<query>/*.parquet` |
| `cpt <out> <model> [budget]` | `scripts/cpt/tokenize.sh <out>` then `pretrain_1B.sh` or `pretrain_4B.sh <out>` (afterok) | `tokenized/<out>/merged_indexes_balanced/<budget>/`, `checkpoints/<out>/<name>_pretrain_<budget>/global_step_*/huggingface` |
| `eval <dir-or-id>` | `scripts/eval/merge_hf.sh` for an `actor` dir, then `simple_eval_param.sh` | JSON reports next to the model, or `checkpoints/eval/<id>/` |
| `example` | the six steps of the worked example, chained with `--dependency=afterok` | as above |

`<model>` is a Hugging Face id or a local directory everywhere (`verl/utils/fs.py` passes ids
through). The model family is inferred from the name (`olmo`+`1b`, `olmo`+`7b`, `qwen`+`0.6b`,
`1.7b`, `4b`); set `FAMILY=` when it cannot be. `NAME` (experiment prefix) defaults to the model's
basename, minus trailing `global_step_N/actor/huggingface` components. `MODEL_GLOB=` (newest match)
lets a chained RL job point at a checkpoint that does not exist yet.

## Environment variables (scripts/env.sh)

| Variable | Default | Used by |
|---|---|---|
| `VERL_DIR` | the repository root | every script (`cd`) |
| `DATA_DIR` | `$VERL_DIR/datasets` | RL scripts (`<set>/train.parquet`), General Reasoner verifier at `general-reasoner-verifier/` |
| `MODEL_DIR` | `$VERL_DIR/models` | optional local models; CPT scripts fall back to `$MODEL_DIR/$MODEL_NAME` when `MODEL_PATH` is unset |
| `CKPT_DIR` | `$VERL_DIR/checkpoints` | documentation only; runs are written to `checkpoints/<project>/<experiment>` relative to `VERL_DIR` (`trainer.default_local_dir`) |
| `HF_HOME` | not set | set with `HF_HUB_OFFLINE=1` on clusters without internet on compute nodes; `simple_eval_param.sh` then uses `$HF_HOME/datasets` |
| `INFINI_GRAM_INDEX_DIR` | unset | `retrieve`, `scripts/retrieval/*.sh`: holds `dolmino-mix-1124/`, `olmoe-mix-0924-nodclm/`, `olmoe-mix-0924-dclm/` |
| `OLMO_DIR` | unset | `stage1/` scripts only |

Per-job variables (passed by `run.sh`, settable by hand): `MODEL_PATH`, `MODEL_NAME`, `MODEL_GLOB`,
`SEED` (`grpo_olmo2_1b_seed.sh`), `TOTAL_STEPS` (`grpo_qwen3_1.7b_general_reasoner.sh`), `TOKEN_BUDGET`,
`TOKENIZED_DIR`, `EXPERIMENT_NAME`, `INFINI_GRAM_BASE`, `DATA_DIRS` (CPT), `QUERIES_FILE`, `INDEX`,
`OUT` (retrieval), `RUN_DIR`, `STEP`, `N`, `TOP`, `MIN_COUNT` (mining), `ACTOR_DIR` (merge),
`OUT_DIR` (evaluation and pass@k), `DATASET`, `SPLIT`, `K`, `MAX_SAMPLES`, `PROMPT_STYLE`, `SCORER`,
`TEMPERATURE`, `MAX_TOKENS`, `TAG` (pass@k).

## Data

```bash
python data_preprocess/gsm8k.py --local_dir $DATA_DIR/gsm8k                                  # openai/gsm8k
python data_preprocess/mmlu.py --data_path cais/mmlu --local_dir $DATA_DIR/mmlu_processed      # train + validation
python data_preprocess/qa.py --data_sources triviaqa --local_dir $DATA_DIR/triviaqa_new        # FlashRAG TriviaQA train
python data_preprocess/qa_test.py --data_sources triviaqa --local_dir $DATA_DIR/triviaqa_new   # test_1000.parquet
python data_preprocess/social_iqa.py --data_path $DATA_DIR/social_iqa_raw --local_dir $DATA_DIR/social_iqa
python data_preprocess/general_reasoner.py --local-dir $DATA_DIR/webinstruct-verified         # TIGER-Lab/WebInstruct-verified
huggingface-cli download TIGER-Lab/general-verifier --local-dir $DATA_DIR/general-reasoner-verifier
```

The multi-task mixture (`multi_weighted`) is GSM8K x8, MMLU x1, TriviaQA x1, Social IQa x2 train
parquet files concatenated (`MULTI_REPEATS` in the RL scripts), validated on GSM8K test (1319),
MMLU validation (1531), TriviaQA test_1000 and Social IQa test (1954); reported as the macro average.
Rewards: GSM8K strict `#### N` (`verl/utils/reward_score/gsm8k.py`), MMLU and Social IQa
`<answer>X</answer>` (`mmlu.py`, `social_iqa.py`, ground truth is a dict), TriviaQA
`search_r1_like_qa_em`, General Reasoner the verifier model.

## Rollout and validation dumps

Every RL run writes `checkpoints/<project>/<run>/rollout_data/<step>.jsonl` (training rollouts of
that step: 2560 lines for 512 prompts x 5 rollouts) and `validation_data/<step>.jsonl` (greedy
outputs on the test sets). Each line is a JSON object with `input` (prompt text), `output`
(response), `score` (the reward: 1 correct, 0 or -1 incorrect), `step`, `data_source`,
`data_split` and the reward's extra fields. Greedy test accuracy at a step is the mean of `score`
over `validation_data/<step>.jsonl`, per `data_source` for the mixture; the paper reports the last
step (210 for GSM8K, 595 for the mixture, 226 for General Reasoner).

## Per-stage details

**Mining** (`scripts/analysis/mine_queries.sh` = `mining/mine_patterns.py --checkpoint_dir <run>
--split train --step <N> --n_min 5 --n_max 5 --min_pattern_size 1 --max_pattern_size 1 --min_support
0.001 --min_count 20 --top_k_items 1000 --top_m_merge 1000 --filter_ngrams --merge_similar
--similarity_threshold 0.9 --common_span_merge --analyze_validation --validation_k 5 --question_field
input --top_k 40`): word *n*-grams of the reasoning span, kept if they occur at least 20 times and in
at least 0.1% of the rollouts, digit/format-dominated candidates removed, near-duplicates (Jaccard
>= 0.9) merged into their longest common span, ranked by conditional accuracy *a(g)*. The paper used
n = 3 to 6 depending on the setting (`N=`); the query export keeps the `TOP` (16) lowest-accuracy
spans with count >= `MIN_COUNT`. Other inputs: `--input_file` for a rollout JSONL
(`generate_rollouts.py` output, see `scripts/mining/`), `--split val`
for `validation_data/`.

**Retrieval** (`mining/search.py -q <queries> -i <index> -o infini-gram-outputs/<out> -w 8`):
local infini-gram indexes of Dolmino-mix 1124 and OLMoE-mix 0924 (non-DCLM and DCLM shards; the
DCLM index is large and slow, hours to a day per query list), 2000-token windows around each match,
one parquet subfolder per query plus `config.json`; searching the three indexes into the same `<out>`
makes the tokenizer merge them. Queries with fewer than 1000 documents are dropped at tokenization
(`MIN_DOCUMENTS`). Controls: `sample_random.sh` (uniform documents, `NUM_DOCS`), `filter_windows.sh`
(`MODE=triggeronly|traversal`), `count_queries.sh` (document counts -> `data/counts/`). The
hand-picked reflection corpus and its neutral control came from the public API index
`v4_olmo-mix-1124_llama` (`mining/infini_gram_api.py`).

**Tokenization and CPT** (`scripts/cpt/tokenize.sh <out>` then `pretrain_1B.sh|pretrain_4B.sh <out>`):
`TOKEN_BUDGET` (35000000 default; 100000000, 1000000000 in the budget sweep) split equally across
query subfolders, `MAX_UPSAMPLE_REPEAT_RATIO=1.0` (a query's pool is repeated at most once when
exhausted, surplus goes to the large queries), 4096-token sequences, output
`tokenized/<out>/merged_indexes_balanced/<budget>/manifest.json`. Training: AdamW, peak LR 5e-5,
10% warmup, cosine decay, weight decay 0.01, 512 sequences per step (about 2.1M tokens), bf16, fresh
optimizer; 16 / 47 / 476 steps for 35M / 100M / 1B tokens; an HF export is written at every
checkpoint (`global_step_*/huggingface`). `pretrain_1B.sh` uses 1 GPU (0.6B to 1.7B models),
`pretrain_4B.sh` 4 GPUs (Qwen3-4B, OLMo2-7B). Replay mixes: `mix_tokenized.sh`
(`TARGETED`, `REPLAY`, `OUT`, `TOTAL`, `TARGETED_SEQS`).

**RL** (`scripts/train_rl/`): GSM8K and the mixture use GRPO with 5 rollouts per prompt, 512 prompts
per step, mini-batch 128, LR 1e-6, clip 0.2, low-variance KL with weight 1e-3, no entropy bonus,
1024/1024 prompt/response tokens, temperature 1.0, 210 steps (15 epochs) on GSM8K and 595 (1 epoch)
on the mixture; General Reasoner uses 8 rollouts, 1024 prompts, mini-batch 256, LR 5e-7,
clip-higher 0.3, KL 1e-4, entropy 1e-3, 2048 response tokens, 226 steps, the verifier reward and
`grpo_qwen3_1.7b_general_reasoner.sh` / `grpo_qwen3_4b_general_reasoner.sh`.
`grpo_olmo2_1b_seed.sh` takes `SEED` (data order; vLLM sampling is not seeded).
All RL scripts use 4 GPUs, `trainer.resume_mode=auto`, and keep one checkpoint.

**Evaluation**: `scripts/eval/merge_hf.sh` (`ACTOR_DIR=.../global_step_N/actor`) exports
`actor/huggingface`; `simple_eval_param.sh` serves it with vLLM and runs GSM8K, MATH-500, Minerva,
OlympiadBench, AMC, AIME 2024/2025 and GPQA greedily with the rule grader (`--checker local`:
normalized match + math_verify); `evaluation/simple-evals/regrade_html.py` re-grades saved runs
(`scripts/analysis/regrade.sh`). pass@k: `scripts/analysis/generate_passk.sh`
(`MODEL_PATH`, `DATASET`, `SPLIT`, `K=32`, `MAX_SAMPLES`, `PROMPT_STYLE=verl_gsm8k`,
`SCORER=verl_gsm8k`, `TEMPERATURE=0.7`, `MAX_TOKENS=8192` for General Reasoner) ->
`rescore_files.sh` (`FILES=`, rule-graded `*.rescored.jsonl`).

## SLURM and offline clusters

Every script in `scripts/` and `stage1/` is an sbatch script with a generic header (nodes, GPUs,
memory, time) and no partition or account: pass them through `SBATCH_ARGS` or `sbatch --partition=...`.
The scripts activate nothing: submit from a shell whose Python environment (or container) is the
one to use; sbatch exports it to the job. Jobs run from `VERL_DIR`. On compute nodes without
internet, download the datasets, models and the HF evaluation datasets first, set `HF_HOME` to that
cache and `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1`; `run.sh` passes the environment through.
`VLLM_USE_FLASHINFER_SAMPLER=0` is set by the vLLM-based scripts (avoids a FlashInfer JIT build).
The paper's jobs ran on one node with 4 GPUs (RL, CPT of 4B/7B models) or 1 GPU (CPT of 1B models,
evaluation, rollouts); wall-clock: GSM8K GRPO 1B about 2.6 h, mixture GRPO 10 to 17 h, General
Reasoner about 80 h for 4B, CPT 0.3 h (35M) to 8.6 h (1B) on 1 GPU, Dolmino retrieval minutes,
DCLM retrieval up to a day.

## stage1/

The "insert the repair after pretraining stage 1" rows of Table 4 use the OLMo trainer, not verl:
`stage1/README.md` has the setup (pinned allenai/OLMo checkout plus `olmo.patch`), the configs for
CPT after stage 1, the shortened stage 2, the replay chains, and the hand-off to `run.sh rl` /
`scripts/train_rl/grpo_olmo2_1b_seed.sh`.

## Paper experiments

| Paper | Script(s) |
|---|---|
| Table 1 (failure *n*-grams and their conditional accuracy *a(g)*) | `./run.sh mine` (`mining/mine_patterns.py`); *a(g)* is read from the `patterns_*.json` it writes and from the rollout dumps |
| Table 2 (main results) and appendix table "settings in which CPT did not help" | `scripts/cpt/*.sh`, `scripts/train_rl/*.sh`; General Reasoner rows via `scripts/eval/merge_hf.sh` + `simple_eval_param.sh`; final-step `validation_data/<step>.jsonl` |
| Figure 3 (pass@k) | `scripts/analysis/generate_passk.sh` -> `rescore_files.sh` (`*.rescored.jsonl`); `scripts/experiments/launch_passk_qwen06b.sh`, `launch_passk_gr17b.sh` |
| Table 4 (where to insert the repair) and its appendix table | `stage1/`, `scripts/train_rl/grpo_olmo2_1b_seed.sh`, `scripts/experiments/launch.sh`, `scripts/retrieval/filter_windows.sh`, `scripts/cpt/shards_to_olmo.sh` |
| Table 5 (CPT token budget) | `scripts/cpt/tokenize.sh` with `TOKEN_BUDGET` 35M / 100M / 1B, `pretrain_1B.sh`, `pretrain_4B.sh` |
| Appendix: General Reasoner (RL and before RL) | `scripts/train_rl/grpo_qwen3_4b_general_reasoner.sh`, `grpo_qwen3_1.7b_general_reasoner.sh`; `scripts/experiments/launch_prerl_qwen17b.sh`; `scripts/eval/simple_eval_param.sh`, `scripts/analysis/regrade.sh` |
| Appendix: replay sweeps | `scripts/experiments/launch_replay.sh`, `launch_replay_multi.sh`, `launch_replay_multi2.sh`; `scripts/cpt/mix_tokenized.sh`, `scripts/retrieval/sample_random.sh`; stage-1 chains A/B/C in `stage1/configs/1B/replay/` |
| Appendix: retrieval queries | `data/queries/*.txt`, `scripts/retrieval/search_infini_gram.sh`, `mining/infini_gram_api.py` |
| Appendix: *n*-gram frequency in the corpus | `scripts/retrieval/count_queries.sh` (`mining/count_queries.py`); results in `data/counts/*.json` |
| Appendix: hyperparameters | `scripts/train_rl/*.sh`, `scripts/cpt/*.sh` |

The scripts that typeset the paper's tables and drew its figures are not included; the small
artifacts they produced (`data/*.json`: failure five-gram sets and failure-state curves) are.

## Conventions

- `run.sh` is the only entry point users need; when adding a step, add a subcommand that wraps a
  script in `scripts/` rather than documenting a manual command.
- Do not edit verl core beyond the files listed under "What differs from upstream verl"; put new
  code in `mining/`, `scripts/`, `evaluation/` or `data_preprocess/`.
- Never commit `datasets/`, `models/`, `checkpoints/`, `tokenized/`, `infini-gram-outputs/`,
  `logs/` or parquet files (all git-ignored); `data/` holds only small text/JSON artifacts.
- Scripts take their inputs from environment variables and a dataset/corpus name argument, carry
  a generic `#SBATCH` header without partition or account, activate no environment, and `cd` to
  `VERL_DIR`. Model arguments must accept a Hugging Face id as well as a local directory (no
  directory-exists tests on `MODEL_PATH`).
- No cluster paths, user names or secrets in the tree; `OPENAI_API_KEY` is read from the environment
  only where an OpenAI-compatible endpoint is used.
- One release commit; nothing in this repository is pushed to the private development forks.
