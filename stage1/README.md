# Inserting the repair after pretraining stage 1 (OLMo2-1B)

The "after stage 1" rows of Table 4 and the stage-1 replay sweep (appendix) continue pretraining
OLMo2-1B **inside its original pretraining schedule**: the targeted corpus is trained with the
[OLMo](https://github.com/allenai/OLMo) trainer from the final stage-1 checkpoint of
`allenai/OLMo-2-0425-1B` (continuing the stage-1 linear schedule at LR 7.4e-5), followed by an
identical shortened stage 2 (400 steps x 512 x 4096 tokens of the official stage-2 mix) for every
condition, HuggingFace conversion, and then the RL scripts of this repository.

This directory holds everything that was added to a pinned OLMo checkout for that pipeline. It does
not vendor OLMo itself.

```
olmo.patch                     the one code change applied to olmo/checkpoint.py (see below)
configs/1B/OLMo2-1B-stage1.yaml                 the official stage-1 config (as used, with a local tokenizer path)
configs/1B/OLMo2-1B-continue-pretrain.yaml      CPT on the targeted corpus after stage 1 (35M; 175M / 435M by max_duration)
configs/1B/OLMo2-1B-stage2-seed42.yaml          the shortened stage 2 that follows every CPT condition
configs/1B/replay/{A,B,C}*.yaml                 replay sweep: A = 35M targeted + 400M random, B = 435M random,
                                                C = 435M targeted + 400M random, each with its -stage2 config
download_checkpoints.py, download_ckpts.sh      download an official unsharded OLMo checkpoint from the configs/official-*/*.csv lists
download_data.sh                                download the official stage-2 .npy shards listed in data/stage2/paths.txt
prepare_data.sh, prepare_memmap_dataset.py      tokenize retrieved documents (json.gz) into OLMo memmap .npy files
run_config.sh                                   SLURM launcher: torchrun train.py <config>
convert_param.sh, convert_to_hf.sh              latest-unsharded -> HuggingFace (scripts/convert_olmo2_to_hf.py)
search_infini_gram.sh                           the retrieval queries of the Olmo2-7B multi-task corpus (uses ../mining/search.py)
```

`olmo.patch` changes `olmo/checkpoint.py` only: a `pathlib._local` shim so checkpoints written under
Python 3.13 load under 3.12, an `fsync` of the checkpoint subdirectories, a 30 s instead of 10 s
wait for them on network file systems, and a barrier after that wait (a rank that finished early
could rename the temporary checkpoint directory while slower ranks were still checking it).
`prepare_memmap_dataset.py` is upstream's `scripts/prepare_memmap_dataset.py` with one change:
local `.gz` files are opened with `gzip.open`, which handles the tiny or empty shards that some
queries produce.

## Setup

```bash
git clone https://github.com/allenai/OLMo
cd OLMo
git checkout 090253da
git apply ../where-rl-breaks/stage1/olmo.patch
cp -r ../where-rl-breaks/stage1/configs/1B configs/
cp ../where-rl-breaks/stage1/*.sh ../where-rl-breaks/stage1/*.py .
pip install -e .[all]
```

The scripts run from the OLMo checkout (set `OLMO_DIR` to it; `scripts/env.sh` of this repository leaves it unset). Paths
inside the configs are relative to it: `olmo_data/tokenizers/allenai_dolma2.json` (in the checkout),
`data/…` and `checkpoints/…` below it, and `../models/olmo2-1b-stage1-unsharded` for the base
checkpoint. Edit `load_path`, `save_folder` and `data.paths` as needed; OLMo configs do not expand
environment variables.

## Pipeline A, in order

1. **Base checkpoint.** The final stage-1 checkpoint of OLMo2-1B is a public allenai release
   (step 1907359 in `configs/official-0425/OLMo-2-0425-1B.csv`):

   ```bash
   python download_checkpoints.py download configs/official-0425/OLMo-2-0425-1B.csv --step 1907359 --save-dir ../models/olmo2-1b-stage1-unsharded
   ```

   (`download_ckpts.sh` shows the same for the 7B stage-2 checkpoint.)

2. **Stage-2 data** (identical for every condition). Put the `.npy` URLs of the official stage-2
   config into `data/stage2/paths.txt`, one `- http://…` line each, and download them:

   ```bash
   mkdir -p data/stage2
   grep -oE 'http://olmo-data.org/preprocessed/\S+' configs/official-0425/OLMo2-1B-stage2-seed42.yaml | sed 's/^/- /' > data/stage2/paths.txt
   bash download_data.sh
   ```

   `configs/1B/OLMo2-1B-stage2-seed42.yaml` lists the subset of shards that the 400-step run reads.

3. **Targeted corpus.** Retrieve the documents with the main repository
   (`mining/infini_gram_api.py` for the public `v4_olmo-mix-1124_llama` API index, which built the
   hand-picked reflection corpus and its neutral-query control; `mining/search.py` for local
   indexes, see `search_infini_gram.sh`), then tokenize each `*_dedup_*.json.gz` into memmap shards:

   ```bash
   sbatch prepare_data.sh infini-gram-outputs/<retrieval dir>/v4_olmo-mix-1124_llama
   # -> data/infini-gram/<retrieval dir>_v4_olmo-mix-1124_llama/<query>/*.npy
   ```

   List the resulting `.npy` files under `data.paths` of the CPT config. The replay mixes use random
   Olmo-mix documents converted with `scripts/cpt/shards_to_olmo.sh` of the main repository
   (`data/random_olmomix/random_*.npy`, 100M tokens each).

4. **Continued pretraining after stage 1** (4 GPUs; 35M tokens take about 1.3 h):

   ```bash
   sbatch --job-name=OLMo2-1B-stage1-continue-pretrain-35MT run_config.sh configs/1B/OLMo2-1B-continue-pretrain.yaml
   ```

   `max_duration: 35e6T` / `175e6T` / `435e6T` selects the budget (`stop_at` must cover it:
   tokens / (512 x 4096) + 10). The matched control uses the same config with the control corpus
   under `data.paths`. The replay conditions are `configs/1B/replay/{A,B,C}_*.yaml`.

5. **Shortened stage 2** (identical for every condition, about 2.2 h): set `load_path` to the
   `latest-unsharded` directory of step 4 and run

   ```bash
   sbatch --job-name=OLMo2-1B-...-stage2-seed42 run_config.sh configs/1B/OLMo2-1B-stage2-seed42.yaml
   ```

   (`configs/1B/replay/*-stage2.yaml` for the replay runs). The no-CPT baseline is this step run
   directly from the stage-1 checkpoint.

6. **Convert to HuggingFace:**

   ```bash
   sbatch convert_param.sh checkpoints/OLMo-1B/<run>      # -> <run>/latest-unsharded-hf
   ```

7. **RL and analysis** with the main repository, pointing `MODEL_PATH` at the converted model:

   ```bash
   cd ../where-rl-breaks
   ./run.sh rl $OLMO_DIR/checkpoints/OLMo-1B/<run>/latest-unsharded-hf gsm8k NAME=<run>
   # or, for RL seeds: source scripts/env.sh; MODEL_PATH=... MODEL_NAME=<run> SEED=2 sbatch scripts/train_rl/grpo_olmo2_1b_seed.sh gsm8k
   ```

   `scripts/experiments/launch.sh` (phase 1) and `launch_replay.sh` chain the RL seeds and the
   replay runs; the pass@k and failure-state analyses then read the RL run's `rollout_data/`.
