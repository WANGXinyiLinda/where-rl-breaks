#!/bin/bash
# Environment for every script in scripts/ and stage1/. ./run.sh sources it for you; source it yourself only when
# calling a script in scripts/ directly:  source scripts/env.sh
# Every default lives inside the repository, so nothing has to be set for the quickstart. Override any variable
# before sourcing (or in the shell that calls ./run.sh), e.g. DATA_DIR=/mnt/data ./run.sh data gsm8k.

# Root of this repository (the directory that contains verl/, mining/, scripts/, run.sh).
export VERL_DIR=${VERL_DIR:-"$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"}

# RL datasets as parquet files, written by `./run.sh data` (data_preprocess/*.py):
# ${DATA_DIR}/gsm8k/{train,test}.parquet, mmlu_processed/, triviaqa_new/, social_iqa/, webinstruct-verified/,
# and the General Reasoner verifier model at ${DATA_DIR}/general-reasoner-verifier.
export DATA_DIR=${DATA_DIR:-"${VERL_DIR}/datasets"}

# Optional local copies of base models (${MODEL_DIR}/<name>). Every command also accepts a Hugging Face model id
# (allenai/OLMo-2-0425-1B, Qwen/Qwen3-4B-Base, ...) or any local HF directory, so this is only a convention.
export MODEL_DIR=${MODEL_DIR:-"${VERL_DIR}/models"}

# RL and CPT runs: checkpoints/<project>/<experiment>/ (trainer.default_local_dir in
# verl/trainer/config/ppo_trainer.yaml); the mining and analysis scripts read rollout_data/ and validation_data/ there.
export CKPT_DIR=${CKPT_DIR:-"${VERL_DIR}/checkpoints"}

# HF_HOME is left alone: set it (and HF_HUB_OFFLINE=1) only on clusters whose compute nodes have no internet access.


# Only for `./run.sh retrieve` and scripts/retrieval/*.sh: local infini-gram indexes, one directory per corpus
# (dolmino-mix-1124, olmoe-mix-0924-nodclm, olmoe-mix-0924-dclm) built with infini_gram's indexer.
# Unset by default; the retrieval commands fail with a message when it is missing.
export INFINI_GRAM_INDEX_DIR=${INFINI_GRAM_INDEX_DIR:-}

# Only for stage1/ (the "repair after pretraining stage 1" pipeline): an allenai/OLMo checkout prepared as in
# stage1/README.md. Unset by default.
export OLMO_DIR=${OLMO_DIR:-}
